"""CLI for vn-river-flood (`vnflood backfill | train | plots | predict`)."""
from __future__ import annotations

import logging
from pathlib import Path

import typer

from . import __version__
from .config import DEFAULT_DATA_DIR, DEFAULT_MODELS_DIR, DEFAULT_REPORTS_DIR, HORIZONS

app = typer.Typer(
    help="Spatial-temporal river discharge forecasting & extreme flood warning for Vietnam.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode=None,
)


def _setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    if not verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)


@app.command("version")
def version_cmd() -> None:
    typer.echo(f"vn-river-flood {__version__}")


@app.command("backfill")
def backfill_cmd(
    start: str = typer.Option("2015-01-01", help="Start date YYYY-MM-DD."),
    end: str = typer.Option(None, help="End date YYYY-MM-DD (default: today - 5 days)."),
    data_dir: Path = typer.Option(DEFAULT_DATA_DIR, "--data-dir", "-d"),
    verbose: bool = typer.Option(False, "-v"),
) -> None:
    """Backfill 12 years of daily GloFAS discharge & basin rainfall Parquet."""
    from .backfill import backfill_all

    _setup_logging(verbose)
    for name, path in backfill_all(start_date=start, end_date=end, data_dir=data_dir).items():
        typer.echo(f"wrote {name:<16} -> {path}")


@app.command("train")
def train_cmd(
    data_dir: Path = typer.Option(DEFAULT_DATA_DIR, "--data-dir", "-d"),
    models_dir: Path = typer.Option(DEFAULT_MODELS_DIR, "--models-dir", "-m"),
    reports_dir: Path = typer.Option(DEFAULT_REPORTS_DIR, "--reports-dir", "-r"),
    eval_years: int = typer.Option(6, help="Number of recent full years for walk-forward CV."),
    verbose: bool = typer.Option(False, "-v"),
) -> None:
    """Train per-basin models, run spatial/log1p ablations & CQR calibration."""
    from .train import train_all

    _setup_logging(verbose)
    res = train_all(
        data_dir=data_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        horizons=HORIZONS,
        eval_years=eval_years,
    )
    for _bid, bres in res["basins"].items():
        typer.echo(f"\n=== {bres['label']} ===")
        for h, hr in bres["horizons"].items():
            mp = hr["models"]["persistence"]
            ml = hr["models"]["lgbm_local"]
            ms = hr["models"]["lgbm_spatial"]
            mr = hr["models"]["lgbm_spatial_raw_q"]
            typer.echo(
                f"  +{h}d  PersNSE={mp['nse']:.3f}  LocalNSE={ml['nse']:.3f}  "
                f"SpatialNSE={ms['nse']:.3f}  KGE={ms['kge']:.3f}  Q95_F1={ms['q95_f1']:.3f}  "
                f"RawCov={100 * mr['coverage_80']:.1f}% -> CQR={100 * ms['coverage_80']:.1f}%"
            )
    typer.echo(f"\nreport -> {reports_dir / 'evaluation.md'}")


@app.command("plots")
def plots_cmd(
    data_dir: Path = DEFAULT_DATA_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> None:
    """Generate hydrographs, ablation, and CQR calibration plots."""
    from .plots import generate_all_plots

    for p in generate_all_plots(data_dir=data_dir, reports_dir=reports_dir):
        typer.echo(f"figure -> {p}")


@app.command("predict")
def predict_cmd(
    data_dir: Path = DEFAULT_DATA_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    alert: bool = typer.Option(False, "--alert", help="Send Telegram alert if >= Q95."),
) -> None:
    """Generate live +1d/+3d/+5d/+7d flood forecasts per basin."""
    from .predict import predict_latest

    _setup_logging(False)
    rows = predict_latest(
        data_dir=data_dir, models_dir=models_dir, reports_dir=reports_dir, alert=alert
    )
    typer.echo(
        f"{'Basin':<26} {'Lead':>4}  {'Target':<10}  {'Now':>8}  "
        f"{'Pred':>8}  {'CQR P10–P90':<17}  {'GloFAS':>8}  {'Status'}"
    )
    for r in rows:
        gf = f"{r['glofas_mean']:,.0f}" if r["glofas_mean"] is not None else "—"
        band = f"{r['cqr_p10']:,.0f}–{r['cqr_p90']:,.0f}"
        typer.echo(
            f"{r['label']:<26} +{r['horizon_d']}d   {r['target_date']:<10}  "
            f"{r['current_q']:>8,.0f}  {r['pred_q']:>8,.0f}  {band:<17}  "
            f"{gf:>8}  {r['alert_level']}"
        )


if __name__ == "__main__":
    app()
