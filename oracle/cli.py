"""Command line interface for ORACLE."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
from urllib import request

from . import __version__
from .schema import get_schema


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_NAME = "oracle"
MODEL_ARCHIVE_NAME = "ORACLE_model_bundle.tar.gz"
MODEL_CHECKSUM_NAME = "ORACLE_model_bundle.sha256"
MODEL_RELEASE_BASE_URL = "https://github.com/Teichlab/ORACLE/releases/latest/download"
DEFAULT_MODEL_ARCHIVE_URL = f"{MODEL_RELEASE_BASE_URL}/{MODEL_ARCHIVE_NAME}"
DEFAULT_MODEL_CHECKSUM_URL = f"{MODEL_RELEASE_BASE_URL}/{MODEL_CHECKSUM_NAME}"


def _default_model_cache_root() -> Path:
    configured = os.environ.get("ORACLE_MODEL_CACHE")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".cache" / "oracle" / "models"


def _default_bundle_cache_dir() -> Path:
    for env_key in ("ORACLE_MODEL_DIR", "ORACLE_BUNDLE_DIR"):
        configured = os.environ.get(env_key)
        if configured:
            return Path(configured).expanduser()
    return _default_model_cache_root() / DEFAULT_MODEL_NAME


DEFAULT_BUNDLE_DIR = str(_default_bundle_cache_dir())
DEFAULT_MODEL_CARD = str(_default_bundle_cache_dir() / "model_card.json")
DEFAULT_RELEASE_ENCODER = str(_default_bundle_cache_dir() / "encoder")
DEFAULT_RELEASE_ARTIFACT = str(_default_bundle_cache_dir() / "classifier")
DEFAULT_RELEASE_EMBEDDING_KEY = "X_oracle"


def _parse_hidden_dims(value: str) -> tuple[int, ...]:
    dims = tuple(int(part) for part in value.split(",") if part.strip())
    if not dims:
        raise argparse.ArgumentTypeError("Expected at least one hidden dimension")
    if any(dim <= 0 for dim in dims):
        raise argparse.ArgumentTypeError("Hidden dimensions must be positive integers")
    return dims


def _resolve_local_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.exists() or candidate.is_absolute():
        return candidate
    rooted = PROJECT_ROOT / candidate
    if rooted.exists():
        return rooted
    return candidate


def _read_json(path: str | Path) -> dict:
    resolved = _resolve_local_path(path)
    with resolved.open(encoding="utf-8") as handle:
        return json.load(handle)


def _print_bundle_info(bundle_dir: str | Path, as_json: bool) -> None:
    resolved = _resolve_local_path(bundle_dir)
    manifest = _read_json(resolved / "MODEL_MANIFEST.json")
    if as_json:
        print(json.dumps({"bundle": str(resolved), "manifest": manifest}, indent=2, ensure_ascii=False))
        return
    print(f"ORACLE version: {__version__}")
    print(f"Model bundle: {resolved}")
    print(f"Project: {manifest.get('project', 'HOCA')}")
    print(f"Training cap: {manifest.get('cap', 'all')}")
    print(f"Classes (Level 4): {manifest.get('n_classes', 'NA')}")
    print(f"Embedding dimensions: {manifest.get('feature_dimensions', 'NA')}")
    print(f"Uncertainty score: {manifest.get('uncertainty_score', 'NA')}")
    print(f"Seed: {manifest.get('seed', 'NA')}")


def _print_model_card(path: str | Path, as_json: bool) -> None:
    card_path = _resolve_local_path(path)
    card = _read_json(card_path)
    if as_json:
        print(json.dumps(card, indent=2, ensure_ascii=False))
        return

    print(f"ORACLE version: {__version__}")
    print(f"Model card: {card_path}")
    print(f"Selection: {card.get('selection', 'NA')}")
    encoder = card.get("encoder", {})
    classifier = card.get("classifier_artifact", {})
    if encoder:
        print(f"Encoder: {encoder.get('model_dir', 'NA')}")
        print(
            "Encoder validation level4: "
            f"accuracy={encoder.get('validation_accuracy_level4', 'NA')}, "
            f"macro_F1={encoder.get('validation_macro_f1_level4', 'NA')}"
        )
    if classifier:
        print(f"Classifier artifact: {classifier.get('artifact', 'NA')}")
        print(f"Classifier: {classifier.get('classifier', 'NA')}")
        metrics = classifier.get("heldout_metrics", {})
        if metrics:
            print(
                "Classifier held-out level4: "
                f"accuracy={metrics.get('level4_accuracy', 'NA')}, "
                f"macro_F1={metrics.get('level4_macro_f1', 'NA')}"
            )


def _print_artifact_info(path: str | Path, as_json: bool) -> None:
    artifact = _resolve_local_path(path)
    payload: dict[str, object] = {"artifact": str(artifact)}
    for filename in ["manifest.json", "metrics.json", "training_summary.json", "summary.json"]:
        file_path = artifact / filename
        if file_path.exists():
            payload[filename.removesuffix(".json")] = _read_json(file_path)
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    print(f"Artifact: {artifact}")
    manifest = payload.get("manifest")
    summary = payload.get("summary")
    metrics = payload.get("metrics")
    training_summary = payload.get("training_summary")
    if isinstance(manifest, dict):
        print(f"Model id: {manifest.get('model_id', artifact.name)}")
        print(f"Feature backend: {manifest.get('feature_backend', 'NA')}")
        print(f"Model mode: {manifest.get('model_mode', 'NA')}")
    if isinstance(summary, dict):
        print(f"Mode: {summary.get('mode', 'NA')}")
        print(f"Label level: {summary.get('label_level', 'NA')}")
        print(f"Max cells per class: {summary.get('max_cells_per_class', 'NA')}")
        print(f"Best validation macro F1: {summary.get('best_val_macro_f1', 'NA')}")
    if isinstance(metrics, dict):
        for level in ["level1", "level2", "level3", "level4"]:
            key = f"{level}_macro_f1"
            if key in metrics:
                print(f"{level} macro F1: {metrics[key]}")
    if isinstance(training_summary, dict):
        print(f"Classifier: {training_summary.get('classifier', 'NA')}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_to_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with request.urlopen(url) as response, destination.open("wb") as handle:
        shutil.copyfileobj(response, handle)


def _read_checksum(value: str) -> str:
    candidate = Path(value).expanduser()
    if candidate.exists():
        text = candidate.read_text(encoding="utf-8")
    elif value.startswith(("http://", "https://")):
        with request.urlopen(value) as response:
            text = response.read().decode("utf-8")
    else:
        text = value
    checksum = text.strip().split()[0]
    if len(checksum) != 64:
        raise ValueError(f"Expected a SHA256 checksum, got: {checksum}")
    return checksum.lower()


def _safe_extract_tar_gz(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with tarfile.open(archive, "r:gz") as handle:
        for member in handle.getmembers():
            member_path = (destination / member.name).resolve()
            if member_path != root and root not in member_path.parents:
                raise ValueError(f"Unsafe archive member path: {member.name}")
        handle.extractall(destination)


def _install_model_archive(archive: Path, outdir: Path, model: str, force: bool) -> Path:
    target = outdir / model
    if target.exists():
        if not force:
            return target
        shutil.rmtree(target)

    staging = outdir / f".{model}.extracting"
    if staging.exists():
        shutil.rmtree(staging)
    _safe_extract_tar_gz(archive, staging)

    candidates = [
        staging / model,
        staging / "model_bundle",
        staging / "oracle" / "resources" / model,
        staging,
    ]
    source = None
    for candidate in candidates:
        is_bundle = (candidate / "MODEL_MANIFEST.json").is_file() and (
            candidate / "scgpt_best_model.pt"
        ).is_file()
        is_split = (candidate / "encoder").is_dir() and (candidate / "classifier").is_dir()
        if is_bundle or is_split:
            source = candidate
            break
    if source is None:
        shutil.rmtree(staging)
        raise ValueError(
            "Could not find a valid ORACLE model bundle (MODEL_MANIFEST.json + scgpt_best_model.pt "
            f"or encoder/ + classifier/) inside {archive}"
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(target))
    if staging.exists():
        shutil.rmtree(staging)
    return target


def _download_model(args: argparse.Namespace) -> Path:
    outdir = Path(args.outdir).expanduser()
    target = outdir / args.model
    if target.exists() and not args.force:
        print(f"Model already exists: {target}")
        print("Use --force to replace it.")
        return target

    url = args.url or DEFAULT_MODEL_ARCHIVE_URL
    sha256_spec = args.sha256 or DEFAULT_MODEL_CHECKSUM_URL

    downloads = outdir / "_downloads"
    archive = downloads / Path(url).name
    if args.force or not archive.exists():
        print(f"Downloading {url}")
        _download_to_file(url, archive)

    if not args.no_checksum:
        expected = _read_checksum(sha256_spec)
        observed = _sha256_file(archive)
        if observed.lower() != expected:
            raise ValueError(
                "SHA256 checksum mismatch for downloaded model archive: "
                f"expected {expected}, observed {observed}"
            )

    installed = _install_model_archive(
        archive=archive,
        outdir=outdir,
        model=args.model,
        force=args.force,
    )
    print(f"Installed ORACLE model bundle to {installed}")
    if installed != _default_bundle_cache_dir():
        print(f"Set ORACLE_MODEL_DIR={installed} or pass --bundle {installed} to oracle run-query.")
    return installed


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog or Path(sys.argv[0]).name,
        description=(
            "ORACLE: oral-adapted scGPT embedding, Level 1-4 annotation, "
            "and calibrated 1-MSP uncertainty scoring."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show installed ORACLE model bundle or artifact metadata")
    p_info.add_argument("--bundle", default=DEFAULT_BUNDLE_DIR)
    p_info.add_argument("--model-card")
    p_info.add_argument("--artifact")
    p_info.add_argument("--json", action="store_true")

    p_download = sub.add_parser(
        "download-model",
        help="Download ORACLE model bundle from GitHub Releases or a compatible URL",
    )
    p_download.add_argument("--model", default=DEFAULT_MODEL_NAME)
    p_download.add_argument("--url")
    p_download.add_argument("--sha256")
    p_download.add_argument("--outdir", default=str(_default_model_cache_root()))
    p_download.add_argument("--force", action="store_true")
    p_download.add_argument("--no-checksum", action="store_true")

    p_inspect = sub.add_parser("inspect", help="Inspect a reference h5ad schema")
    p_inspect.add_argument("--h5ad")
    p_inspect.add_argument("--mode", choices=["joint", "healthy"], required=True)
    p_inspect.add_argument("--outdir", required=True)

    p_train = sub.add_parser("train", help="Train a downstream classifier artifact")
    p_train.add_argument("--h5ad")
    p_train.add_argument("--mode", choices=["joint", "healthy"], required=True)
    p_train.add_argument("--outdir", required=True)
    p_train.add_argument("--feature-backend", choices=["obsm", "expression"], default="obsm")
    p_train.add_argument("--embedding-key", default="X_scVI")
    p_train.add_argument("--matrix-layer", default="counts")
    p_train.add_argument("--normalize-total", type=float, default=10000.0)
    p_train.add_argument("--no-log1p", action="store_true")
    p_train.add_argument("--max-cells-per-class", type=int, default=None)
    p_train.add_argument("--balance-level", choices=["level1", "level2", "level3", "level4"], default="level4")
    p_train.add_argument(
        "--classifier",
        choices=["centroid", "logistic", "torch-logistic", "torch-mlp"],
        default="torch-logistic",
    )
    p_train.add_argument("--test-size", type=float, default=0.2)
    p_train.add_argument("--random-state", type=int, default=100)
    p_train.add_argument("--unknown-quantile", type=float, default=0.95)
    p_train.add_argument("--logistic-alpha", type=float, default=1e-5)
    p_train.add_argument("--logistic-max-iter", type=int, default=1000)
    p_train.add_argument("--logistic-tol", type=float, default=1e-4)
    p_train.add_argument("--logistic-n-jobs", type=int, default=-1)
    p_train.add_argument("--torch-epochs", type=int, default=40)
    p_train.add_argument("--torch-batch-size", type=int, default=16384)
    p_train.add_argument("--torch-lr", type=float, default=1e-2)
    p_train.add_argument("--torch-weight-decay", type=float, default=1e-4)
    p_train.add_argument("--torch-class-weight-power", type=float, default=1.0)
    p_train.add_argument("--torch-device", default="auto")
    p_train.add_argument("--mlp-hidden-dims", type=_parse_hidden_dims, default=(512,))
    p_train.add_argument("--mlp-dropout", type=float, default=0.1)
    p_train.add_argument(
        "--torch-no-cache-data-on-device",
        action="store_true",
        help="Keep training tensors on CPU and transfer batches to the torch device.",
    )

    p_annotate = sub.add_parser("annotate-table", help="Write prediction table from a classifier artifact")
    p_annotate.add_argument("--h5ad", required=True)
    p_annotate.add_argument("--artifact")
    p_annotate.add_argument("--mode", choices=["joint", "healthy"])
    p_annotate.add_argument("--out-csv", required=True)
    p_annotate.add_argument("--embedding-key")
    p_annotate.add_argument("--max-cells", type=int)
    p_annotate.add_argument("--obs-filter-column")
    p_annotate.add_argument("--obs-filter-value")
    p_annotate.add_argument(
        "--label-policy",
        choices=["tumor", "non_tumor"],
        default="tumor",
        help="Prediction label space: tumor keeps all 154 labels; non_tumor masks tumor-source epithelial labels.",
    )

    p_annotate_h5ad = sub.add_parser(
        "annotate-h5ad",
        aliases=["annotate"],
        help="Write prediction columns into a new h5ad obs table",
    )
    p_annotate_h5ad.add_argument("--h5ad", required=True)
    p_annotate_h5ad.add_argument("--artifact")
    p_annotate_h5ad.add_argument("--mode", choices=["joint", "healthy"])
    p_annotate_h5ad.add_argument("--out-h5ad", required=True)
    p_annotate_h5ad.add_argument("--embedding-key")
    p_annotate_h5ad.add_argument("--max-cells", type=int)
    p_annotate_h5ad.add_argument("--obs-filter-column")
    p_annotate_h5ad.add_argument("--obs-filter-value")
    p_annotate_h5ad.add_argument(
        "--label-policy",
        choices=["tumor", "non_tumor"],
        default="tumor",
        help="Prediction label space: tumor keeps all 154 labels; non_tumor masks tumor-source epithelial labels.",
    )

    p_embed = sub.add_parser(
        "embed-query",
        aliases=["embed"],
        help="Embed a query h5ad with an scGPT encoder",
    )
    p_embed.add_argument("--h5ad", required=True)
    p_embed.add_argument("--out-h5ad", required=True)
    p_embed.add_argument("--model-dir", required=True)
    p_embed.add_argument("--embedding-key", default=DEFAULT_RELEASE_EMBEDDING_KEY)
    p_embed.add_argument("--matrix-layer", default="counts")
    p_embed.add_argument("--batch-size", type=int, default=128)
    p_embed.add_argument("--max-length", type=int, default=1200)
    p_embed.add_argument("--device", default="cuda")
    p_embed.add_argument("--use-fast-transformer", action="store_true")
    p_embed.add_argument("--num-workers", type=int, default=0)
    p_embed.add_argument("--no-umap", action="store_true")
    p_embed.add_argument("--neighbors", type=int, default=30)
    p_embed.add_argument("--metric", default="cosine")
    p_embed.add_argument("--min-dist", type=float, default=0.35)
    p_embed.add_argument("--random-state", type=int, default=100)
    p_embed.add_argument("--max-cells", type=int)
    p_embed.add_argument("--make-obs-names-unique", action="store_true")
    p_embed.add_argument("--out-stats-json")

    p_discover = sub.add_parser(
        "discover-unknown",
        aliases=["discover"],
        help="Prioritize high-uncertainty candidate states from an annotated query h5ad",
    )
    p_discover.add_argument("--h5ad", required=True)
    p_discover.add_argument("--outdir", required=True)
    p_discover.add_argument("--prediction-table")
    p_discover.add_argument("--rep-key")
    p_discover.add_argument("--cluster-key")
    p_discover.add_argument("--level", default="level4")
    p_discover.add_argument("--sample-column", default="sample_id_raw")
    p_discover.add_argument("--n-neighbors", type=int, default=30)
    p_discover.add_argument("--resolution", type=float, default=1.0)
    p_discover.add_argument("--metric", default="cosine")
    p_discover.add_argument("--random-state", type=int, default=100)
    p_discover.add_argument("--min-cells", type=int, default=20)
    p_discover.add_argument("--top-n-labels", type=int, default=35)
    p_discover.add_argument("--max-candidate-clusters", type=int, default=12)
    p_discover.add_argument("--n-top-markers", type=int, default=30)
    p_discover.add_argument("--point-size", type=float, default=7.0)
    p_discover.add_argument("--font-size", type=float, default=7.0)
    p_discover.add_argument(
        "--assume-lognorm",
        action="store_true",
        help="Treat adata.X as already log-normalized for marker program scoring.",
    )
    p_discover.add_argument(
        "--no-annotated-h5ad",
        action="store_true",
        help="Skip writing unknown_discovery_annotated.h5ad.",
    )

    p_run = sub.add_parser(
        "run-query",
        aliases=["run"],
        help="Run the ORACLE embedding, annotation, and uncertainty workflow",
    )
    p_run.add_argument("--h5ad", required=True)
    p_run.add_argument("--outdir", required=True)
    p_run.add_argument("--bundle", default=DEFAULT_BUNDLE_DIR)
    p_run.add_argument("--model-dir", help="Custom encoder directory")
    p_run.add_argument("--artifact", help="Custom classifier artifact directory")
    p_run.add_argument("--embedding-key", default=DEFAULT_RELEASE_EMBEDDING_KEY)
    p_run.add_argument("--matrix-layer", default="counts")
    p_run.add_argument("--device", default="cuda")
    p_run.add_argument("--batch-size", type=int, default=128)
    p_run.add_argument("--max-length", type=int, default=1200)
    p_run.add_argument("--max-cells", type=int)
    p_run.add_argument("--make-obs-names-unique", action="store_true")
    p_run.add_argument("--no-umap", action="store_true")
    p_run.add_argument("--skip-discovery", action="store_true")
    p_run.add_argument("--sample-column", default="sample_id_raw")
    p_run.add_argument("--unknown-level", default="level4")
    p_run.add_argument("--n-neighbors", type=int, default=30)
    p_run.add_argument("--resolution", type=float, default=1.0)
    p_run.add_argument("--metric", default="cosine")
    p_run.add_argument("--random-state", type=int, default=100)
    p_run.add_argument("--assume-lognorm", action="store_true")
    p_run.add_argument(
        "--label-policy",
        choices=["tumor", "non_tumor"],
        default="tumor",
        help="Prediction label space: tumor keeps all 154 labels; non_tumor masks tumor-source epithelial labels.",
    )
    return parser


def _default_h5ad(mode: str, h5ad: str | None) -> str:
    if h5ad:
        return h5ad
    return get_schema(mode).default_reference


def _default_artifact(mode: str | None, artifact: str | None) -> str:
    if artifact:
        return artifact
    if mode:
        return get_schema(mode).default_artifact
    raise ValueError("Either --artifact or --mode is required")


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "info":
        if args.artifact:
            _print_artifact_info(args.artifact, args.json)
        elif args.model_card:
            _print_model_card(args.model_card, args.json)
        elif (_resolve_local_path(args.bundle) / "MODEL_MANIFEST.json").is_file():
            _print_bundle_info(args.bundle, args.json)
        elif Path(DEFAULT_MODEL_CARD).is_file():
            _print_model_card(DEFAULT_MODEL_CARD, args.json)
        else:
            print(f"No model bundle installed at {args.bundle}. Run `oracle download-model` to install it.")
    elif args.command == "download-model":
        _download_model(args)
    elif args.command == "inspect":
        from .inspect import inspect_reference

        h5ad = _default_h5ad(args.mode, args.h5ad)
        out = inspect_reference(h5ad=h5ad, mode=args.mode, outdir=args.outdir)
        print(f"Wrote inspection reports to {out}")
    elif args.command == "train":
        from .train import train_artifact

        h5ad = _default_h5ad(args.mode, args.h5ad)
        out = train_artifact(
            h5ad=h5ad,
            mode=args.mode,
            outdir=args.outdir,
            feature_backend=args.feature_backend,
            embedding_key=args.embedding_key,
            matrix_layer=args.matrix_layer,
            normalize_total=args.normalize_total,
            log1p=not args.no_log1p,
            max_cells_per_class=args.max_cells_per_class,
            balance_level=args.balance_level,
            classifier=args.classifier,
            logistic_alpha=args.logistic_alpha,
            logistic_max_iter=args.logistic_max_iter,
            logistic_tol=args.logistic_tol,
            logistic_n_jobs=args.logistic_n_jobs,
            torch_epochs=args.torch_epochs,
            torch_batch_size=args.torch_batch_size,
            torch_lr=args.torch_lr,
            torch_weight_decay=args.torch_weight_decay,
            torch_class_weight_power=args.torch_class_weight_power,
            torch_device=args.torch_device,
            torch_cache_data_on_device=not args.torch_no_cache_data_on_device,
            mlp_hidden_dims=args.mlp_hidden_dims,
            mlp_dropout=args.mlp_dropout,
            test_size=args.test_size,
            random_state=args.random_state,
            unknown_quantile=args.unknown_quantile,
        )
        print(f"Wrote training artifact to {out}")
    elif args.command == "annotate-table":
        from .predict import annotate_table

        try:
            artifact = _default_artifact(args.mode, args.artifact)
        except ValueError as exc:
            parser.error(str(exc))
        out = annotate_table(
            h5ad=args.h5ad,
            artifact=artifact,
            out_csv=args.out_csv,
            embedding_key=args.embedding_key,
            max_cells=args.max_cells,
            obs_filter_column=args.obs_filter_column,
            obs_filter_value=args.obs_filter_value,
            label_policy=args.label_policy,
        )
        print(f"Wrote annotation table to {out}")
    elif args.command in {"annotate-h5ad", "annotate"}:
        from .predict import annotate_h5ad

        try:
            artifact = _default_artifact(args.mode, args.artifact)
        except ValueError as exc:
            parser.error(str(exc))
        out = annotate_h5ad(
            h5ad=args.h5ad,
            artifact=artifact,
            out_h5ad=args.out_h5ad,
            embedding_key=args.embedding_key,
            max_cells=args.max_cells,
            obs_filter_column=args.obs_filter_column,
            obs_filter_value=args.obs_filter_value,
            label_policy=args.label_policy,
        )
        print(f"Wrote annotated h5ad to {out}")
    elif args.command in {"embed-query", "embed"}:
        from .embed import embed_query_h5ad

        out = embed_query_h5ad(
            h5ad=args.h5ad,
            out_h5ad=args.out_h5ad,
            model_dir=args.model_dir,
            embedding_key=args.embedding_key,
            matrix_layer=args.matrix_layer,
            batch_size=args.batch_size,
            max_length=args.max_length,
            device=args.device,
            use_fast_transformer=args.use_fast_transformer,
            num_workers=args.num_workers,
            compute_umap=not args.no_umap,
            neighbors=args.neighbors,
            metric=args.metric,
            min_dist=args.min_dist,
            random_state=args.random_state,
            max_cells=args.max_cells,
            make_obs_names_unique=args.make_obs_names_unique,
            out_stats_json=args.out_stats_json,
        )
        print(f"Wrote embedded query h5ad to {out}")
    elif args.command in {"discover-unknown", "discover"}:
        from .discovery import discover_unknown_states

        out = discover_unknown_states(
            h5ad=args.h5ad,
            outdir=args.outdir,
            prediction_table=args.prediction_table,
            rep_key=args.rep_key,
            cluster_key=args.cluster_key,
            level=args.level,
            sample_column=args.sample_column,
            n_neighbors=args.n_neighbors,
            resolution=args.resolution,
            metric=args.metric,
            random_state=args.random_state,
            min_cells=args.min_cells,
            top_n_labels=args.top_n_labels,
            max_candidate_clusters=args.max_candidate_clusters,
            n_top_markers=args.n_top_markers,
            point_size=args.point_size,
            font_size=args.font_size,
            assume_lognorm=args.assume_lognorm,
            write_annotated_h5ad=not args.no_annotated_h5ad,
        )
        print(f"Wrote unknown discovery report to {out}")
    elif args.command in {"run-query", "run"}:
        from .discovery import discover_unknown_states

        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        use_separate = bool(args.model_dir or args.artifact)
        if not use_separate:
            from .bundle import run_bundle_query

            annotated_h5ad = run_bundle_query(
                h5ad=args.h5ad,
                bundle_dir=args.bundle,
                outdir=outdir,
                label_policy=args.label_policy,
                matrix_layer=args.matrix_layer,
                embedding_key=args.embedding_key,
                device=args.device,
                compute_umap=not args.no_umap,
                n_neighbors=args.n_neighbors,
                metric=args.metric,
                random_state=args.random_state,
                max_cells=args.max_cells,
                make_obs_names_unique=args.make_obs_names_unique,
            )
        else:
            from .embed import embed_query_h5ad
            from .predict import annotate_h5ad

            embedded_h5ad = outdir / "query_oracle_embedded.h5ad"
            annotated_h5ad = outdir / "query_oracle_annotated.h5ad"
            embed_query_h5ad(
                h5ad=args.h5ad,
                out_h5ad=str(embedded_h5ad),
                model_dir=args.model_dir or DEFAULT_RELEASE_ENCODER,
                embedding_key=args.embedding_key,
                matrix_layer=args.matrix_layer,
                batch_size=args.batch_size,
                max_length=args.max_length,
                device=args.device,
                compute_umap=not args.no_umap,
                neighbors=args.n_neighbors,
                metric=args.metric,
                random_state=args.random_state,
                max_cells=args.max_cells,
                make_obs_names_unique=args.make_obs_names_unique,
            )
            annotate_h5ad(
                h5ad=str(embedded_h5ad),
                artifact=args.artifact or DEFAULT_RELEASE_ARTIFACT,
                out_h5ad=str(annotated_h5ad),
                embedding_key=args.embedding_key,
                label_policy=args.label_policy,
            )
        if not args.skip_discovery:
            discover_unknown_states(
                h5ad=str(annotated_h5ad),
                outdir=str(outdir / "unknown_discovery"),
                rep_key=args.embedding_key,
                level=args.unknown_level,
                sample_column=args.sample_column,
                n_neighbors=args.n_neighbors,
                resolution=args.resolution,
                metric=args.metric,
                random_state=args.random_state,
                assume_lognorm=args.assume_lognorm,
            )
        print(f"Wrote query run outputs to {outdir}")
    else:
        parser.error(f"Unknown command {args.command}")


def inspect_main() -> None:
    main(["inspect", *sys.argv[1:]])


def train_main() -> None:
    main(["train", *sys.argv[1:]])


def annotate_table_main() -> None:
    main(["annotate-table", *sys.argv[1:]])


def annotate_h5ad_main() -> None:
    main(["annotate-h5ad", *sys.argv[1:]])


def embed_query_main() -> None:
    main(["embed-query", *sys.argv[1:]])


def discover_unknown_main() -> None:
    main(["discover-unknown", *sys.argv[1:]])


def run_query_main() -> None:
    main(["run-query", *sys.argv[1:]])


def download_model_main() -> None:
    main(["download-model", *sys.argv[1:]])


if __name__ == "__main__":
    main()
