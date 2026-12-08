"""Download only selected files of a Kaggle notebook's output (the CLI always pulls everything, e.g. 6 GB of audio).

    python kaggle/fetch_output.py honggiangtrnh/vieaccentasr-kd-prepare-vimd --out kaggle_out/C0 \
        --include 'prepare_summary\\.json$' 'eda/'
    python kaggle/fetch_output.py honggiangtrnh/vieaccentasr-kd-g1 --out kaggle_out/G1 \
        --include '/eval/' 'efficiency\\.json$' 'train_log\\.jsonl$' 'run_meta\\.json$' '^reports/' '\\.log$'
    python kaggle/fetch_output.py <kernel> --list            # list output files and sizes only

The notebook log is always saved as <out>/<kernel-slug>.log.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import requests


def list_output(kernel: str):
    """Yield (file_name, url) for every output file, following pagination; return the log via .log attribute."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

    api = KaggleApi()
    api.authenticate()
    owner, slug = kernel.split("/", 1)
    files, log, token = [], "", None
    with api.build_kaggle_client() as client:
        while True:
            req = ApiListKernelSessionOutputRequest()
            req.user_name, req.kernel_slug = owner, slug
            if token:
                req.page_token = token
            resp = client.kernels.kernels_api_client.list_kernel_session_output(req)
            files += [(f.file_name, f.url) for f in resp.files]
            log = log or (resp.log or "")
            token = resp.next_page_token
            if not token:
                break
    return files, log


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kernel", help="<owner>/<slug>")
    ap.add_argument("--out", type=Path, default=Path("kaggle_out"))
    ap.add_argument("--include", nargs="*", default=[], help="regexes on the output path; none = log only")
    ap.add_argument("--list", action="store_true", help="only print the output file names")
    args = ap.parse_args(argv)

    files, log = list_output(args.kernel)
    if args.list:
        for name, _ in files:
            print(name)
        print(f"{len(files)} files")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.kernel.split('/', 1)[1]}.log").write_text(log, encoding="utf-8")
    pats = [re.compile(p) for p in args.include]
    picked = [(n, u) for n, u in files if any(p.search(n) for p in pats)]
    for name, url in picked:
        dst = args.out / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(url, timeout=600)
        r.raise_for_status()
        dst.write_bytes(r.content)
    print(f"{len(picked)}/{len(files)} files + log -> {args.out}")


if __name__ == "__main__":
    main()
