def test_import_oracle() -> None:
    import oracle

    assert oracle.__name__ == "oracle"
    assert oracle.__version__ == "0.1.0"


def test_cli_accepts_non_tumor_label_policy() -> None:
    from oracle.cli import build_parser

    parser = build_parser("oracle")
    args = parser.parse_args(
        [
            "annotate-h5ad",
            "--h5ad",
            "query.h5ad",
            "--artifact",
            "artifact",
            "--out-h5ad",
            "out.h5ad",
            "--label-policy",
            "non_tumor",
        ]
    )
    assert args.label_policy == "non_tumor"


def test_cli_accepts_download_model_command() -> None:
    from oracle.cli import build_parser

    parser = build_parser("oracle")
    args = parser.parse_args(
        [
            "download-model",
            "--url",
            "https://example.org/model.tar.gz",
            "--sha256",
            "0" * 64,
            "--outdir",
            "/tmp/oracle-models",
        ]
    )
    assert args.command == "download-model"
    assert args.model == "cap5000"
