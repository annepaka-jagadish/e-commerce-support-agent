import argparse

from support_agent.rag.sources import amazon_help, catalog_fetch


def main() -> None:
    p = argparse.ArgumentParser(prog="support_agent.rag")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="acquire raw data for one source")
    f.add_argument("source", choices=["amazon_in", "catalog"])
    f.add_argument("--max-pages", type=int, default=250)
    f.add_argument("--max-depth", type=int, default=2)
    f.add_argument("--layer", type=int, default=None)

    r = sub.add_parser("register-manual", help="add hand-downloaded files to the manifest")
    r.add_argument("--layer", type=int, required=True)
    r.add_argument("--doc-type", required=True)

    args = p.parse_args()
    if args.cmd == "fetch" and args.source == "amazon_in":
        amazon_help.crawl(args.max_pages, args.max_depth)
    elif args.cmd == "fetch":
        catalog_fetch.fetch(args.layer)
    elif args.cmd == "register-manual":
        catalog_fetch.register_manual(args.layer, args.doc_type)


if __name__ == "__main__":
    main()
