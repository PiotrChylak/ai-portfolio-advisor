"""
Abstrakcyjne interfejsy (Protocol / ABC) dla wszystkich rozszerzalnych komponentów systemu.
Dzięki odseparowaniu kontraktów od implementacji można łatwo wymienić:
- źródło danych cenowych (CoinGecko -> Binance / Polygon / Yahoo Finance),
- źródło wiadomości i social media (RSS / X API v2 / Nitter / GDELT),
- dostawcę GPR (oficjalny szereg Caldary-Iacoviello / własny plik CSV / proxy tekstowe),
- silnik NLP (FinBERT / Lexicon / Gemini / OpenAI / lokalny Ollama),
- kanał powiadomień (Email SMTP / Telegram / Discord / Slack / Webhook).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any
import pandas as pd

from core.models import BehavioralMacroSnapshot, MarketSnapshot, NewsItem, Recommendation, AlertItem


class MarketDataProvider(ABC):
    """Interfejs dostawcy danych ilościowych (notowania bieżące i historyczne)."""

    @abstractmethod
    def fetch_current_markets(self, asset_ids: list[str]) -> dict[str, MarketSnapshot]:
        """Pobiera bieżące ceny, wolumeny i zmiany 24h dla listy aktywów."""

    @abstractmethod
    def fetch_historical_series(self, asset_id: str, days: int = 90) -> pd.DataFrame:
        """
        Zwraca DataFrame z kolumnami ['timestamp', 'price', 'volume']
        posortowany rosnąco według czasu UTC.
        """


class NewsSourceProvider(ABC):
    """Interfejs dostawcy danych jakościowych (portale informacyjne / platforma X)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Nazwa źródła danych."""

    @abstractmethod
    def fetch_items(self, limit: int = 30) -> list[NewsItem]:
        """Pobiera listę surowych wiadomości/wpisów do dalszej analizy NLP."""


class GPRProvider(ABC):
    """Interfejs dostawcy dziennego Indeksu Ryzyka Geopolitycznego (GPR)."""

    @abstractmethod
    def fetch_gpr_series(self, news_items: list[NewsItem] | None = None) -> pd.DataFrame:
        """Zwraca DataFrame z kolumnami ['date', 'gpr', 'gpr_ma_30', 'source']."""


class SentimentProvider(ABC):
    """Interfejs silnika NLP wyliczającego wynik sentymentu dla tekstu."""

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """Identyfikator wykorzystywanego modelu NLP."""

    @abstractmethod
    def score_text(self, text: str) -> tuple[float, str]:
        """
        Ocenia wydźwięk tekstu.
        Zwraca krotkę (score w [-1.0, +1.0], label w {'POSITIVE', 'NEGATIVE', 'NEUTRAL'}).
        """


class RationaleProvider(ABC):
    """Interfejs generatora zwięzłych, zrozumiałych uzasadnień rekomendacji (AI/szablon)."""

    @abstractmethod
    def generate_rationale(
        self,
        recommendation: Recommendation,
        technical_details: dict[str, Any],
        cognitive_details: dict[str, Any],
        macro_snapshot: BehavioralMacroSnapshot,
    ) -> str:
        """Buduje uzasadnienie decyzji inwestycyjnej w języku użytkownika."""


class NotificationChannel(ABC):
    """Interfejs kanału dostarczania raportów harmonogramowych i alertów krytycznych."""

    @property
    @abstractmethod
    def channel_name(self) -> str:
        """Nazwa kanału powiadomień."""

    @abstractmethod
    def send_report(self, subject: str, html_body: str, text_body: str) -> tuple[bool, str]:
        """Wysyła raport zbiorczy. Zwraca (sukces, komunikat statusu)."""

    @abstractmethod
    def send_alert(self, alert: AlertItem) -> tuple[bool, str]:
        """Wysyła natychmiastowy alert asynchroniczny."""
