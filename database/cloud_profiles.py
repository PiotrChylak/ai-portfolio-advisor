"""
Trwałe profile użytkowników z synchronizacją do Google Cloud Storage (GCS) oraz lokalnym fallbackiem.

Architektura (Opcja 1 — Cloud Run + Cloud Storage):
- Każdy zarejestrowany użytkownik posiada w pełni odizolowany plik SQLite (`profiles/user_<profile_id>.db`)
  przechowywany w prywatnym buckecie Google Cloud Storage (lub lokalnie w `database/profiles/`).
- Rejestr profili (`profiles/_registry.json`) zapisuje wyłącznie bezpieczne skróty haseł
  PBKDF2-HMAC-SHA256 (200 000 iteracji + 16-bajtowa kryptograficzna sól) z optymistycznym blokowaniem
  generacji (`if_generation_match`), eliminując ryzyko wyścigu przy równoległej rejestracji.
- Zapisy do GCS używają `sqlite3.Connection.backup()`, dzięki czemu nawet przy włączonym trybie WAL
  do chmury trafia ZAWSZE spójny, samowystarczalny pojedynczy plik bazy danych.
- Współdzielony cache Gemini AI oraz dzienne liczniki budżetu (`shared/shared_cache.db`) mogą być
  opcjonalnie utrwalane w tym samym buckecie, aby uśpienie kontenera Cloud Run nie resetowało cache.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


USERNAME_RE = re.compile(r"^[a-zA-Z0-9._-]{3,32}$")
PBKDF2_ITERATIONS = 200_000
MAX_LOGIN_FAILURES = 5
LOGIN_FAILURE_WINDOW_SEC = 300.0
LOGIN_LOCKOUT_SEC = 30.0


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_username(username: str) -> str:
    return (username or "").strip().lower()


def validate_username(username: str) -> tuple[bool, str]:
    clean = (username or "").strip()
    if not USERNAME_RE.match(clean):
        return (
            False,
            "Login musi mieć od 3 do 32 znaków (dozwolone litery, cyfry oraz znaki . _ -).",
        )
    if normalize_username(clean) in {"guest", "gosc", "gość", "admin", "root", "system", "_registry"}:
        return False, "Ta nazwa profilu jest zarezerwowana — wybierz inny login."
    return True, ""


def validate_password(password: str) -> tuple[bool, str]:
    pw = password or ""
    if len(pw) < 6:
        return False, "Hasło musi mieć co najmniej 6 znaków."
    if len(pw) > 128:
        return False, "Hasło może mieć maksymalnie 128 znaków."
    return True, ""


def hash_password(password: str, salt_hex: str | None = None, iterations: int = PBKDF2_ITERATIONS) -> tuple[str, str, int]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(iterations))
    return salt.hex(), digest.hex(), int(iterations)


def verify_password(password: str, salt_hex: str, expected_hash_hex: str, iterations: int = PBKDF2_ITERATIONS) -> bool:
    try:
        _, actual_hex, _ = hash_password(password, salt_hex=salt_hex, iterations=iterations)
        return hmac.compare_digest(actual_hex, str(expected_hash_hex or ""))
    except Exception:
        return False


def _remove_sqlite_sidecars(db_path: str) -> None:
    """Usuwa pliki `-wal` i `-shm`, aby świeżo pobrana baza nie zmieszała się ze starym dziennikiem WAL."""
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = f"{db_path}{suffix}"
        if os.path.exists(sidecar):
            try:
                os.remove(sidecar)
            except OSError:
                pass


def create_consistent_sqlite_snapshot(src_db_path: str, dst_snapshot_path: str) -> bool:
    """
    Tworzy atomowy, spójny, jednoplikowy zrzut bazy SQLite (odporny na tryb WAL) przez API `sqlite3.backup()`.
    """
    if not src_db_path or not os.path.exists(src_db_path):
        return False
    dst_dir = os.path.dirname(os.path.abspath(dst_snapshot_path))
    if dst_dir:
        os.makedirs(dst_dir, exist_ok=True)
    tmp_path = f"{dst_snapshot_path}.{uuid.uuid4().hex[:8]}.tmp"
    src_conn: sqlite3.Connection | None = None
    dst_conn: sqlite3.Connection | None = None
    try:
        src_conn = sqlite3.connect(src_db_path, timeout=20.0)
        dst_conn = sqlite3.connect(tmp_path, timeout=20.0)
        dst_conn.execute("PRAGMA journal_mode=DELETE;")
        src_conn.backup(dst_conn)
        dst_conn.commit()
        dst_conn.close()
        dst_conn = None
        src_conn.close()
        src_conn = None
        _remove_sqlite_sidecars(tmp_path)
        os.replace(tmp_path, dst_snapshot_path)
        return True
    except Exception:
        for conn in (dst_conn, src_conn):
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        return False


class _PreconditionFailedError(Exception):
    """Błąd optymistycznego blokowania (równoczesny zapis rejestru profili)."""


class _ObjectStore:
    """Minimalna abstrakcja magazynu obiektowego (Google Cloud Storage lub lokalny katalog)."""

    backend_name: str = "local"

    def download_bytes_with_generation(self, key: str) -> tuple[bytes | None, int]:
        raise NotImplementedError

    def upload_bytes_with_generation(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
        if_generation_match: int | None = None,
    ) -> int:
        raise NotImplementedError

    def download_file(self, key: str, dst_path: str) -> bool:
        raise NotImplementedError

    def upload_file(self, key: str, src_path: str, content_type: str = "application/octet-stream") -> None:
        raise NotImplementedError

    def exists(self, key: str) -> bool:
        raise NotImplementedError


class _LocalDirObjectStore(_ObjectStore):
    """Lokalny magazyn obiektowy (do pracy lokalnej z profilami i testów jednostkowych)."""

    backend_name = "local_profiles"

    def __init__(self, root_dir: str):
        self.root_dir = os.path.abspath(root_dir)
        self._lock = threading.Lock()
        self._generations: dict[str, int] = {}
        os.makedirs(self.root_dir, exist_ok=True)

    def _path_for(self, key: str) -> str:
        safe_rel = key.lstrip("/").replace("/", os.sep)
        full = os.path.abspath(os.path.join(self.root_dir, safe_rel))
        if not full.startswith(self.root_dir):
            raise ValueError("Nieprawidłowa ścieżka obiektu.")
        return full

    def download_bytes_with_generation(self, key: str) -> tuple[bytes | None, int]:
        with self._lock:
            path = self._path_for(key)
            if not os.path.exists(path):
                return None, 0
            with open(path, "rb") as f:
                data = f.read()
            gen = self._generations.get(key, max(1, int(os.path.getmtime(path) * 1000)))
            self._generations[key] = gen
            return data, gen

    def upload_bytes_with_generation(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
        if_generation_match: int | None = None,
    ) -> int:
        with self._lock:
            path = self._path_for(key)
            exists = os.path.exists(path)
            current_gen = self._generations.get(key, max(1, int(os.path.getmtime(path) * 1000))) if exists else 0
            if if_generation_match is not None and current_gen != if_generation_match:
                raise _PreconditionFailedError("Konflikt wersji rejestru — ponów zapis.")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp_path = f"{path}.{uuid.uuid4().hex[:8]}.tmp"
            with open(tmp_path, "wb") as f:
                f.write(data)
            os.replace(tmp_path, path)
            next_gen = current_gen + 1
            self._generations[key] = next_gen
            return next_gen

    def download_file(self, key: str, dst_path: str) -> bool:
        with self._lock:
            src = self._path_for(key)
            if not os.path.exists(src):
                return False
            os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
            _remove_sqlite_sidecars(dst_path)
            tmp_dst = f"{dst_path}.{uuid.uuid4().hex[:8]}.dl"
            shutil.copy2(src, tmp_dst)
            os.replace(tmp_dst, dst_path)
            return True

    def upload_file(self, key: str, src_path: str, content_type: str = "application/octet-stream") -> None:
        with self._lock:
            dst = self._path_for(key)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            tmp_dst = f"{dst}.{uuid.uuid4().hex[:8]}.up"
            shutil.copy2(src_path, tmp_dst)
            os.replace(tmp_dst, dst)
            self._generations[key] = self._generations.get(key, 0) + 1

    def exists(self, key: str) -> bool:
        return os.path.exists(self._path_for(key))


class _GCSObjectStore(_ObjectStore):
    """Produkcyjny magazyn Google Cloud Storage (ADC na Cloud Run — zero statycznych kluczy JSON)."""

    backend_name = "gcs"

    def __init__(self, bucket_name: str, prefix: str = "ai_advisor"):
        self.bucket_name = bucket_name.strip()
        self.prefix = prefix.strip().strip("/")
        self._client = None
        self._bucket = None
        self._lock = threading.Lock()

    def _get_bucket(self):
        with self._lock:
            if self._bucket is None:
                from google.cloud import storage  # Lazy import — lokalnie nie wymaga paczki GCP

                self._client = storage.Client()
                self._bucket = self._client.bucket(self.bucket_name)
            return self._bucket

    def _blob_name(self, key: str) -> str:
        clean = key.lstrip("/")
        return f"{self.prefix}/{clean}" if self.prefix else clean

    def download_bytes_with_generation(self, key: str) -> tuple[bytes | None, int]:
        from google.api_core.exceptions import NotFound

        blob = self._get_bucket().blob(self._blob_name(key))
        try:
            blob.reload()
            data = blob.download_as_bytes(timeout=20)
            return data, int(blob.generation or 1)
        except NotFound:
            return None, 0

    def upload_bytes_with_generation(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
        if_generation_match: int | None = None,
    ) -> int:
        from google.api_core.exceptions import PreconditionFailed

        blob = self._get_bucket().blob(self._blob_name(key))
        try:
            kwargs: dict[str, Any] = {"content_type": content_type, "timeout": 25}
            if if_generation_match is not None:
                kwargs["if_generation_match"] = int(if_generation_match)
            blob.upload_from_string(data, **kwargs)
            return int(blob.generation or 1)
        except PreconditionFailed as exc:
            raise _PreconditionFailedError("Konflikt generacji obiektu w Cloud Storage.") from exc

    def download_file(self, key: str, dst_path: str) -> bool:
        from google.api_core.exceptions import NotFound

        blob = self._get_bucket().blob(self._blob_name(key))
        os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
        tmp_dst = f"{dst_path}.{uuid.uuid4().hex[:8]}.dl"
        try:
            blob.download_to_filename(tmp_dst, timeout=30)
            _remove_sqlite_sidecars(dst_path)
            os.replace(tmp_dst, dst_path)
            return True
        except NotFound:
            if os.path.exists(tmp_dst):
                try:
                    os.remove(tmp_dst)
                except OSError:
                    pass
            return False
        except Exception:
            if os.path.exists(tmp_dst):
                try:
                    os.remove(tmp_dst)
                except OSError:
                    pass
            raise

    def upload_file(self, key: str, src_path: str, content_type: str = "application/octet-stream") -> None:
        blob = self._get_bucket().blob(self._blob_name(key))
        blob.upload_from_filename(src_path, content_type=content_type, timeout=30)

    def exists(self, key: str) -> bool:
        blob = self._get_bucket().blob(self._blob_name(key))
        return bool(blob.exists(timeout=15))


@dataclass
class ProfileSessionInfo:
    """Metadane aktywnego profilu użytkownika."""

    profile_id: str
    username: str
    display_name: str
    local_db_path: str
    storage_backend: str  # 'gcs' | 'local_profiles'
    created_at: str = ""
    last_sync_at: str = ""


class CloudProfileManager:
    """
    Zarządza rejestracją, logowaniem, zmianą hasła oraz atomową synchronizacją baz SQLite
    poszczególnych użytkowników pomiędzy lokalnym `/tmp` a Google Cloud Storage (lub lokalnym katalogiem).
    """

    REGISTRY_KEY = "profiles/_registry.json"
    SHARED_CACHE_KEY = "shared/shared_cache.db"

    def __init__(
        self,
        store: _ObjectStore,
        work_dir: str,
        max_profiles: int = 50,
    ):
        self.store = store
        self.work_dir = os.path.abspath(work_dir)
        self.max_profiles = max(1, int(max_profiles))
        os.makedirs(self.work_dir, exist_ok=True)

        self._lock = threading.Lock()
        self._login_failures: dict[str, list[float]] = {}
        self._login_locked_until: dict[str, float] = {}
        self._db_to_profile: dict[str, str] = {}
        self._sync_status: dict[str, dict[str, Any]] = {}
        self._shared_cache_bootstrapped = False
        self._last_shared_cache_sync = 0.0
        self._shared_sync_inflight = False

    @property
    def backend_name(self) -> str:
        return self.store.backend_name

    @property
    def is_gcs(self) -> bool:
        return self.store.backend_name == "gcs"

    def _profile_blob_key(self, profile_id: str) -> str:
        return f"profiles/user_{profile_id}.db"

    def _profile_local_path(self, profile_id: str) -> str:
        return os.path.join(self.work_dir, f"profile_{profile_id}.db")

    def _load_registry(self) -> tuple[dict[str, Any], int]:
        raw, gen = self.store.download_bytes_with_generation(self.REGISTRY_KEY)
        if not raw:
            return {"version": 1, "profiles": {}}, 0
        try:
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                return {"version": 1, "profiles": {}}, gen
            profiles = parsed.get("profiles")
            if not isinstance(profiles, dict):
                parsed["profiles"] = {}
            return parsed, gen
        except Exception:
            return {"version": 1, "profiles": {}}, gen

    def _save_registry(self, registry: dict[str, Any], expected_generation: int) -> int:
        payload = json.dumps(registry, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
        return self.store.upload_bytes_with_generation(
            self.REGISTRY_KEY,
            payload,
            content_type="application/json",
            if_generation_match=expected_generation,
        )

    def _check_brute_force(self, username_norm: str) -> tuple[bool, str]:
        now = time.time()
        with self._lock:
            locked_until = self._login_locked_until.get(username_norm, 0.0)
            if now < locked_until:
                wait_s = max(1, int(round(locked_until - now)))
                return False, f"Zbyt wiele nieudanych prób logowania. Spróbuj ponownie za {wait_s} s."
        return True, ""

    def _record_login_failure(self, username_norm: str) -> None:
        now = time.time()
        with self._lock:
            hist = [t for t in self._login_failures.get(username_norm, []) if (now - t) <= LOGIN_FAILURE_WINDOW_SEC]
            hist.append(now)
            self._login_failures[username_norm] = hist
            if len(hist) >= MAX_LOGIN_FAILURES:
                self._login_locked_until[username_norm] = now + LOGIN_LOCKOUT_SEC
                self._login_failures[username_norm] = []

    def _clear_login_failures(self, username_norm: str) -> None:
        with self._lock:
            self._login_failures.pop(username_norm, None)
            self._login_locked_until.pop(username_norm, None)

    def bind_db_path(self, local_db_path: str, profile_id: str) -> None:
        with self._lock:
            self._db_to_profile[os.path.abspath(local_db_path)] = profile_id

    def get_profile_id_for_db(self, local_db_path: str) -> str | None:
        with self._lock:
            return self._db_to_profile.get(os.path.abspath(local_db_path))

    def get_sync_status(self, profile_id: str) -> dict[str, Any]:
        with self._lock:
            return dict(self._sync_status.get(profile_id, {}))

    def list_registered_profiles(self) -> list[dict[str, Any]]:
        """Zwraca listę metadanych wszystkich zarejestrowanych profili (bez skrótów haseł)."""
        reg, _ = self._load_registry()
        profiles = reg.get("profiles") or {}
        out: list[dict[str, Any]] = []
        if not isinstance(profiles, dict):
            return out
        for u_norm, entry in profiles.items():
            if not isinstance(entry, dict) or not entry.get("profile_id"):
                continue
            out.append(
                {
                    "username": str(u_norm),
                    "profile_id": str(entry["profile_id"]),
                    "display_name": str(entry.get("display_name") or u_norm),
                    "created_at": str(entry.get("created_at") or ""),
                    "last_login_at": str(entry.get("last_login_at") or ""),
                }
            )
        out.sort(key=lambda item: item["username"])
        return out

    def download_profile_to_path(self, profile_id: str, dst_path: str) -> bool:
        """Pobiera bazę SQLite profilu do wskazanej ścieżki i wiąże ją do synchronizacji zwrotnej."""
        downloaded = self.store.download_file(self._profile_blob_key(profile_id), dst_path)
        if downloaded:
            self.bind_db_path(dst_path, profile_id)
        return downloaded

    def register_profile(
        self,
        username: str,
        password: str,
        *,
        migrate_from_db_path: str | None = None,
    ) -> tuple[bool, str, ProfileSessionInfo | None]:
        """Rejestruje nowy profil użytkownika i opcjonalnie kopiuje stan z bieżącej sesji Gościa."""
        ok_u, err_u = validate_username(username)
        if not ok_u:
            return False, err_u, None
        ok_p, err_p = validate_password(password)
        if not ok_p:
            return False, err_p, None

        display_name = username.strip()
        u_norm = normalize_username(display_name)
        salt_hex, pw_hash, iters = hash_password(password)
        profile_id = uuid.uuid4().hex[:16]
        now_iso = _utc_now_iso()

        last_err = ""
        for _ in range(3):
            try:
                reg, gen = self._load_registry()
                profiles = reg.setdefault("profiles", {})
                if u_norm in profiles:
                    return False, f"Profil „{display_name}” już istnieje. Przejdź do zakładki Zaloguj się.", None
                if len(profiles) >= self.max_profiles:
                    return (
                        False,
                        f"Osiągnięto limit zarejestrowanych profili ({self.max_profiles}). Skontaktuj się z administratorem.",
                        None,
                    )
                profiles[u_norm] = {
                    "profile_id": profile_id,
                    "display_name": display_name,
                    "salt_hex": salt_hex,
                    "password_hash_hex": pw_hash,
                    "iterations": iters,
                    "created_at": now_iso,
                    "last_login_at": now_iso,
                }
                self._save_registry(reg, expected_generation=gen)
                break
            except _PreconditionFailedError:
                last_err = "Konflikt jednoczesnej rejestracji — spróbuj ponownie."
                continue
            except Exception as exc:
                return False, f"Błąd zapisu rejestru profili: {exc}", None
        else:
            return False, last_err or "Nie udało się zapisać profilu — spróbuj ponownie.", None

        local_path = self._profile_local_path(profile_id)
        _remove_sqlite_sidecars(local_path)
        if migrate_from_db_path and os.path.exists(migrate_from_db_path):
            create_consistent_sqlite_snapshot(migrate_from_db_path, local_path)

        self.bind_db_path(local_path, profile_id)
        last_sync = ""
        if os.path.exists(local_path):
            synced, _ = self.sync_db_path(local_path)
            if synced:
                last_sync = _utc_now_iso()

        info = ProfileSessionInfo(
            profile_id=profile_id,
            username=u_norm,
            display_name=display_name,
            local_db_path=local_path,
            storage_backend=self.backend_name,
            created_at=now_iso,
            last_sync_at=last_sync,
        )
        return True, f"Utworzono profil **{display_name}**.", info

    def authenticate_profile(
        self,
        username: str,
        password: str,
    ) -> tuple[bool, str, ProfileSessionInfo | None]:
        """Weryfikuje dane logowania i pobiera trwałą bazę SQLite użytkownika z magazynu."""
        u_norm = normalize_username(username)
        if not u_norm or not password:
            return False, "Wpisz login oraz hasło.", None

        allowed, lock_msg = self._check_brute_force(u_norm)
        if not allowed:
            return False, lock_msg, None

        try:
            reg, gen = self._load_registry()
        except Exception as exc:
            return False, f"Nie udało się połączyć z magazynem profili: {exc}", None

        entry = reg.get("profiles", {}).get(u_norm)
        if not isinstance(entry, dict):
            self._record_login_failure(u_norm)
            return False, "Nieprawidłowy login lub hasło.", None

        if not verify_password(
            password,
            salt_hex=str(entry.get("salt_hex", "")),
            expected_hash_hex=str(entry.get("password_hash_hex", "")),
            iterations=int(entry.get("iterations", PBKDF2_ITERATIONS)),
        ):
            self._record_login_failure(u_norm)
            return False, "Nieprawidłowy login lub hasło.", None

        self._clear_login_failures(u_norm)
        profile_id = str(entry["profile_id"])
        display_name = str(entry.get("display_name") or username.strip())
        local_path = self._profile_local_path(profile_id)

        try:
            downloaded = self.store.download_file(self._profile_blob_key(profile_id), local_path)
        except Exception as exc:
            return False, f"Zalogowano, ale nie udało się pobrać bazy profilu: {exc}", None

        # Aktualizacja znacznika ostatniego logowania (best-effort)
        try:
            entry["last_login_at"] = _utc_now_iso()
            self._save_registry(reg, expected_generation=gen)
        except Exception:
            pass

        self.bind_db_path(local_path, profile_id)
        now_iso = _utc_now_iso()
        with self._lock:
            self._sync_status[profile_id] = {
                "ok": True,
                "last_sync_at": now_iso if downloaded else "",
                "error": "",
                "backend": self.backend_name,
            }

        info = ProfileSessionInfo(
            profile_id=profile_id,
            username=u_norm,
            display_name=display_name,
            local_db_path=local_path,
            storage_backend=self.backend_name,
            created_at=str(entry.get("created_at", "")),
            last_sync_at=now_iso if downloaded else "",
        )
        msg = (
            f"Witaj ponownie, **{display_name}**! Wczytano Twój zapisany portfel i historię."
            if downloaded
            else f"Zalogowano jako **{display_name}** (nowa baza profilu)."
        )
        return True, msg, info

    def change_password(self, username: str, current_password: str, new_password: str) -> tuple[bool, str]:
        """Zmienia hasło zalogowanego profilu po weryfikacji obecnego hasła."""
        ok_p, err_p = validate_password(new_password)
        if not ok_p:
            return False, err_p
        u_norm = normalize_username(username)

        for _ in range(3):
            try:
                reg, gen = self._load_registry()
                entry = reg.get("profiles", {}).get(u_norm)
                if not isinstance(entry, dict):
                    return False, "Nie znaleziono profilu."
                if not verify_password(
                    current_password,
                    salt_hex=str(entry.get("salt_hex", "")),
                    expected_hash_hex=str(entry.get("password_hash_hex", "")),
                    iterations=int(entry.get("iterations", PBKDF2_ITERATIONS)),
                ):
                    return False, "Obecne hasło jest nieprawidłowe."
                salt_hex, pw_hash, iters = hash_password(new_password)
                entry["salt_hex"] = salt_hex
                entry["password_hash_hex"] = pw_hash
                entry["iterations"] = iters
                entry["password_updated_at"] = _utc_now_iso()
                self._save_registry(reg, expected_generation=gen)
                return True, "Hasło zostało zmienione."
            except _PreconditionFailedError:
                continue
            except Exception as exc:
                return False, f"Błąd zapisu nowego hasła: {exc}"
        return False, "Nie udało się zapisać nowego hasła — spróbuj ponownie."

    def sync_db_path(self, local_db_path: str) -> tuple[bool, str]:
        """Tworzy spójny snapshot WAL-safe i wysyła bazę profilu do GCS / magazynu profili."""
        profile_id = self.get_profile_id_for_db(local_db_path)
        if not profile_id:
            return False, ""
        if not os.path.exists(local_db_path):
            return False, "Brak lokalnego pliku bazy."

        snap_path = f"{local_db_path}.snapshot.db"
        try:
            ok_snap = create_consistent_sqlite_snapshot(local_db_path, snap_path)
            if not ok_snap:
                raise RuntimeError("Nie udało się utworzyć spójnego snapshotu SQLite.")
            self.store.upload_file(
                self._profile_blob_key(profile_id),
                snap_path,
                content_type="application/x-sqlite3",
            )
            now_iso = _utc_now_iso()
            with self._lock:
                self._sync_status[profile_id] = {
                    "ok": True,
                    "last_sync_at": now_iso,
                    "error": "",
                    "backend": self.backend_name,
                }
            return True, now_iso
        except Exception as exc:
            err_txt = str(exc)[:180]
            with self._lock:
                prev = self._sync_status.get(profile_id, {})
                self._sync_status[profile_id] = {
                    "ok": False,
                    "last_sync_at": prev.get("last_sync_at", ""),
                    "error": err_txt,
                    "backend": self.backend_name,
                }
            return False, err_txt
        finally:
            if os.path.exists(snap_path):
                try:
                    os.remove(snap_path)
                except OSError:
                    pass

    def export_db_snapshot_bytes(self, local_db_path: str) -> bytes | None:
        """Zwraca spójny, jednoplikowy zrzut SQLite gotowy do pobrania jako kopia zapasowa."""
        if not local_db_path or not os.path.exists(local_db_path):
            return None
        snap_path = f"{local_db_path}.{uuid.uuid4().hex[:8]}.export.db"
        try:
            if not create_consistent_sqlite_snapshot(local_db_path, snap_path):
                return None
            with open(snap_path, "rb") as f:
                return f.read()
        finally:
            if os.path.exists(snap_path):
                try:
                    os.remove(snap_path)
                except OSError:
                    pass

    # ------------------------------------------------------------------
    # Współdzielony cache Gemini + liczniki dzienne (przetrwają uśpienie Cloud Run)
    # ------------------------------------------------------------------
    def bootstrap_shared_cache(self, local_cache_path: str) -> bool:
        """Jednorazowo pobiera współdzielony cache AI/SMTP z GCS po starcie nowego kontenera."""
        if not self.is_gcs:
            return False
        with self._lock:
            if self._shared_cache_bootstrapped:
                return False
            self._shared_cache_bootstrapped = True
        if os.path.exists(local_cache_path):
            return False
        try:
            return self.store.download_file(self.SHARED_CACHE_KEY, local_cache_path)
        except Exception:
            return False

    def schedule_shared_cache_sync(self, local_cache_path: str, min_interval_sec: float = 30.0) -> None:
        """Asynchronicznie zapisuje współdzielony cache Gemini/SMTP do GCS (z throttlingiem)."""
        if not self.is_gcs or not local_cache_path or not os.path.exists(local_cache_path):
            return
        now = time.time()
        with self._lock:
            if self._shared_sync_inflight or (now - self._last_shared_cache_sync) < min_interval_sec:
                return
            self._shared_sync_inflight = True
            self._last_shared_cache_sync = now

        def _worker() -> None:
            snap_path = f"{local_cache_path}.{uuid.uuid4().hex[:6]}.snap.db"
            try:
                if create_consistent_sqlite_snapshot(local_cache_path, snap_path):
                    self.store.upload_file(
                        self.SHARED_CACHE_KEY,
                        snap_path,
                        content_type="application/x-sqlite3",
                    )
            except Exception:
                pass
            finally:
                if os.path.exists(snap_path):
                    try:
                        os.remove(snap_path)
                    except OSError:
                        pass
                with self._lock:
                    self._shared_sync_inflight = False

        threading.Thread(target=_worker, daemon=True, name="gcs-shared-cache-sync").start()

    def flush_shared_cache_sync(self, local_cache_path: str) -> bool:
        """Synchronicznie zapisuje współdzielony cache AI/SMTP do GCS (dla Cloud Run Job przed wyjściem)."""
        if not self.is_gcs or not local_cache_path or not os.path.exists(local_cache_path):
            return False
        snap_path = f"{local_cache_path}.{uuid.uuid4().hex[:6]}.syncsnap.db"
        try:
            if not create_consistent_sqlite_snapshot(local_cache_path, snap_path):
                return False
            self.store.upload_file(
                self.SHARED_CACHE_KEY,
                snap_path,
                content_type="application/x-sqlite3",
            )
            with self._lock:
                self._last_shared_cache_sync = time.time()
            return True
        except Exception:
            return False
        finally:
            if os.path.exists(snap_path):
                try:
                    os.remove(snap_path)
                except OSError:
                    pass


# ==========================================
# Singleton konfiguracji z `config.py`
# ==========================================
_MANAGER_LOCK = threading.Lock()
_MANAGER_SINGLETON: CloudProfileManager | None = None


def get_profile_manager() -> CloudProfileManager:
    """Zwraca współdzieloną instancję CloudProfileManager (GCS na Cloud Run lub katalog lokalny)."""
    global _MANAGER_SINGLETON
    with _MANAGER_LOCK:
        if _MANAGER_SINGLETON is not None:
            return _MANAGER_SINGLETON

        from config import (
            GCS_BUCKET_NAME,
            GCS_PREFIX,
            IS_CLOUD_RUN,
            LOCAL_PROFILES_DIR,
            MAX_CLOUD_PROFILES,
        )

        if GCS_BUCKET_NAME:
            store: _ObjectStore = _GCSObjectStore(bucket_name=GCS_BUCKET_NAME, prefix=GCS_PREFIX)
            work_dir = os.path.join("/tmp", "ai_advisor_profiles") if IS_CLOUD_RUN else os.path.join(LOCAL_PROFILES_DIR, "_work")
        else:
            store = _LocalDirObjectStore(root_dir=LOCAL_PROFILES_DIR)
            work_dir = os.path.join(LOCAL_PROFILES_DIR, "_work")

        _MANAGER_SINGLETON = CloudProfileManager(
            store=store,
            work_dir=work_dir,
            max_profiles=MAX_CLOUD_PROFILES,
        )
        return _MANAGER_SINGLETON


def reset_profile_manager_for_tests(manager: CloudProfileManager | None = None) -> None:
    """Pomocniczy reset singletona używany wyłącznie w testach jednostkowych."""
    global _MANAGER_SINGLETON
    with _MANAGER_LOCK:
        _MANAGER_SINGLETON = manager


def sync_profile_db_if_bound(local_db_path: str) -> bool:
    """Wywoływane przez DatabaseManager po zapisie — synchronizuje wyłącznie bazy powiązane z profilem."""
    mgr = get_profile_manager()
    if not mgr.get_profile_id_for_db(local_db_path):
        return False
    ok, _ = mgr.sync_db_path(local_db_path)
    return ok


def bootstrap_shared_cache_db(local_cache_path: str) -> bool:
    return get_profile_manager().bootstrap_shared_cache(local_cache_path)


def schedule_shared_cache_sync(local_cache_path: str, min_interval_sec: float = 30.0) -> None:
    get_profile_manager().schedule_shared_cache_sync(local_cache_path, min_interval_sec=min_interval_sec)
