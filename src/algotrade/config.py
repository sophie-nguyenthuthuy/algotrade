from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="", extra="ignore")

    data_dir: Path = Field(default=Path("./data"), alias="ALGOTRADE_DATA_DIR")
    db_path: Path = Field(default=Path("./data/market.duckdb"), alias="ALGOTRADE_DB_PATH")
    runs_dir: Path = Field(default=Path("./runs"), alias="ALGOTRADE_RUNS_DIR")

    binance_api_key: str | None = Field(default=None, alias="BINANCE_API_KEY")
    binance_api_secret: str | None = Field(default=None, alias="BINANCE_API_SECRET")
    binance_testnet_key: str | None = Field(default=None, alias="BINANCE_TESTNET_KEY")
    binance_testnet_secret: str | None = Field(default=None, alias="BINANCE_TESTNET_SECRET")
    alphavantage_key: str | None = Field(default=None, alias="ALPHAVANTAGE_KEY")

    telegram_bot_token: str | None = Field(default=None, alias="TELEGRAM_BOT_TOKEN")
    telegram_chat_id: str | None = Field(default=None, alias="TELEGRAM_CHAT_ID")

    prometheus_port: int = Field(default=9100, alias="PROMETHEUS_PORT")

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
