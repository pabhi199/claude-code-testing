"""CLI entry point for fin_metrics ML pipeline."""

import sys
from pathlib import Path
from datetime import datetime

import click

from src.fin_metrics.config import Config, get_logger
from src.fin_metrics.data_loader import fetch_historical_data
from src.fin_metrics.features import add_technical_indicators
from src.fin_metrics.ml_models import train_prediction_model
from src.fin_metrics.explainability import evaluate_indicator_efficacy
from src.fin_metrics.exceptions import FinMetricsError


@click.command()
@click.option(
    "--config",
    type=click.Path(exists=True),
    default="config.yaml",
    help="Path to configuration YAML file",
)
@click.option(
    "--ticker",
    type=str,
    default=None,
    help="Stock ticker symbol (overrides config)",
)
@click.option(
    "--period",
    type=str,
    default=None,
    help="Data period (e.g., '5y', '1y', '6mo') (overrides config)",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Validate config without downloading data or training model",
)
@click.option(
    "--log-level",
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"]),
    default="INFO",
    help="Logging level",
)
def main(config: str, ticker: str, period: str, dry_run: bool, log_level: str):
    """Run the Financial Metrics ML Pipeline."""
    logger = None
    try:
        # Load configuration
        config_obj = Config.from_yaml(config)

        # Override with CLI arguments if provided
        if ticker:
            config_obj.data.tickers = [ticker]
        if period:
            config_obj.data.period = period

        # Set up logging with file output
        logger = get_logger("fin_metrics", log_level)
        log_file = Path("logs") / f"fin_metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        log_file.parent.mkdir(exist_ok=True)

        # Add file handler to logger
        import logging
        fh = logging.FileHandler(log_file)
        fh.setLevel(getattr(logging, log_level))
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        logger.info(f"Pipeline started. Logs saved to {log_file}")

        click.echo("=" * 50)
        click.echo("   STARTING FIN-METRICS ML PIPELINE")
        click.echo("=" * 50)
        click.echo(f"\nConfiguration:")
        click.echo(f"  Ticker(s): {', '.join(config_obj.data.tickers)}")
        click.echo(f"  Period: {config_obj.data.period}")
        click.echo(f"  Features: {', '.join(config_obj.features.indicators)}")
        click.echo(f"  Model: {config_obj.model.model_type}\n")

        if dry_run:
            click.echo("✓ Configuration validated (dry-run mode)")
            logger.info("Dry-run validation completed successfully")
            return

        # Process all tickers
        all_results = []
        for ticker_sym in config_obj.data.tickers:
            click.echo(f"\n{'─' * 50}")
            click.echo(f"Processing ticker: {ticker_sym}")
            click.echo(f"{'─' * 50}")
            logger.info(f"Starting processing for ticker: {ticker_sym}")

            # 1. Fetch historical data
            click.echo(f"📥 Downloading market data for {ticker_sym}...")
            df = fetch_historical_data(ticker_sym, period=config_obj.data.period)
            click.echo(f"   Downloaded {len(df)} rows of data")
            logger.info(f"Downloaded {len(df)} rows for {ticker_sym}")

            # 2. Engineer features
            click.echo("⚙️  Engineering technical indicators...")
            df_features = add_technical_indicators(df)
            click.echo(f"   Engineered features. {len(df_features)} rows retained")
            logger.info(f"Engineered features for {ticker_sym}: {len(df_features)} rows")

            # 3. Validate required features exist
            missing_features = set(config_obj.features.indicators) - set(df_features.columns)
            if missing_features:
                raise FinMetricsError(
                    f"Missing required features for {ticker_sym}: {', '.join(missing_features)}"
                )
            logger.info(f"Data validation passed for {ticker_sym}")

            # 4. Train model
            click.echo(f"🤖 Training {config_obj.model.model_type} model...")
            model, X_train, X_test = train_prediction_model(
                df=df_features,
                features=config_obj.features.indicators,
                target=config_obj.features.target_column,
            )
            click.echo(f"   Training set: {len(X_train)}, Test set: {len(X_test)}")
            logger.info(f"Model trained for {ticker_sym}: train={len(X_train)}, test={len(X_test)}")

            # 5. Evaluate model performance
            try:
                y_all = df_features.select(config_obj.features.target_column).to_numpy().ravel()
                split_idx = len(X_train)
                y_train = y_all[:split_idx]
                y_test = y_all[split_idx:]
                train_score = model.score(X_train, y_train)
                test_score = model.score(X_test, y_test)
                click.echo(f"   Train R²: {train_score:.4f}, Test R²: {test_score:.4f}")
                logger.info(f"Model performance for {ticker_sym}: train_r2={train_score:.4f}, test_r2={test_score:.4f}")
            except (AttributeError, ValueError, IndexError) as e:
                logger.warning(f"Could not calculate model scores for {ticker_sym}: {e}")

            # 6. Evaluate explainability
            click.echo("🔍 Analyzing feature importance (SHAP)...")
            evaluate_indicator_efficacy(
                model=model,
                X_train=X_train,
                feature_names=config_obj.features.indicators,
            )
            logger.info(f"Feature importance analysis completed for {ticker_sym}")
            all_results.append((ticker_sym, model, X_test))

        click.echo("\n" + "=" * 50)
        click.echo("   ✓ Pipeline Completed Successfully!")
        click.echo(f"   Processed {len(config_obj.data.tickers)} ticker(s)")
        click.echo("=" * 50)
        logger.info(f"Pipeline completed successfully for {len(config_obj.data.tickers)} ticker(s)")

    except FinMetricsError as e:
        click.echo(f"\n❌ Error: {e}", err=True)
        if logger:
            logger.error(f"FinMetricsError: {e}")
        sys.exit(1)
    except FileNotFoundError as e:
        click.echo(f"\n❌ File not found: {e}", err=True)
        if logger:
            logger.error(f"FileNotFoundError: {e}")
        sys.exit(1)
    except ValueError as e:
        click.echo(f"\n❌ Invalid value: {e}", err=True)
        if logger:
            logger.error(f"ValueError: {e}")
        sys.exit(1)
    except Exception as e:
        click.echo(f"\n❌ Unexpected error: {e}", err=True)
        if logger:
            logger.error(f"Unexpected error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
