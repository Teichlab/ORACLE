from pathlib import Path
import tarfile
import json


def test_import_oracle() -> None:
    import oracle
    from oracle.bundle import HOCAClassifier, run_bundle_query

    assert oracle.__name__ == "oracle"
    assert HOCAClassifier is not None
    assert run_bundle_query is not None


def test_cli_accepts_non_tumor_label_policy() -> None:
    from oracle.cli import build_parser

    parser = build_parser("oracle")
    args = parser.parse_args(
        [
            "run-query",
            "--h5ad",
            "query.h5ad",
            "--outdir",
            "out_dir",
            "--bundle",
            "bundle_dir",
            "--label-policy",
            "non_tumor",
        ]
    )
    assert args.label_policy == "non_tumor"
    assert args.bundle == "bundle_dir"
    assert args.random_state == 100


def test_cli_accepts_download_model() -> None:
    from oracle.cli import build_parser

    parser = build_parser("oracle")
    args = parser.parse_args(["download-model", "--outdir", "/tmp/oracle-models"])
    assert args.command == "download-model"
    assert args.model == "oracle"


def test_install_model_archive_accepts_bundle(tmp_path: Path) -> None:
    from oracle.cli import _install_model_archive

    src = tmp_path / "src_bundle"
    src.mkdir()
    (src / "MODEL_MANIFEST.json").write_text(json.dumps({"cap": "all", "n_classes": 154}))
    (src / "scgpt_best_model.pt").write_bytes(b"mock-weights")
    archive = tmp_path / "bundle.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(src, arcname="model_bundle")

    installed = _install_model_archive(archive, tmp_path / "installed", "oracle", force=True)
    assert (installed / "MODEL_MANIFEST.json").is_file()
    assert (installed / "scgpt_best_model.pt").is_file()
