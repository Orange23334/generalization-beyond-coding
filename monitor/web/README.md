# Monitor page

A review page for benchmark leaderboards built from published results. For each benchmark it
lists the scores that papers report, each with the evidence it was checked against: a quote from
the paper that holds the number, the passage that binds the row to the benchmark, and an
attribution check. A row is **clean** when all three hold, **unverified** when something could not
be established, and **refuted** when a check found it wrong; the reason is shown on the row.
Official leaderboards are shown apart from the paper rows. A star marks a usable multi-agent
purpose-built agent to compare against and a diamond a usable single-agent one: verified evidence,
and a repository that was probed and found to implement the method. On benchmarks that had a second, closer audit the rows
show that audit's verdicts, corrections and open questions.

The page has two tabs. *Audit* shows every benchmark of the corpus. *Candidate set* shows a
shortlist: the benchmarks a deployment's readers chose for a comparison and the purpose-built agents
to compare against, built from their stars and comments. The released data holds no shortlist, so
on a page built from it the tab says that the shortlist has not been built. Readers can comment
on a benchmark or on a single row, suggest benchmarks the page lacks, and star benchmarks and
methods. This is the review step between the automated audit (`monitor/audit/`) and
the choice of benchmark and agent pairs (Section 3.1 and the appendix on benchmark selection in
the paper).

The page is one self-contained HTML file built from a template and a data folder. It loads nothing
from the network. A small server serves it and stores the comments and stars. Building and serving
need only the Python standard library (3.8 or newer).

## Quick start

From the repository root:

```
python3 monitor/web/build.py                 # shell.html + monitor/data -> monitor/web/build/monitor.html
python3 monitor/web/serve.py --port 8777     # then open http://127.0.0.1:8777/
```

The released data (`monitor/data`, 557 benchmarks, 14,510 rows) gives a page of about 70 MB. The
built page also opens straight from disk; it then shows no comments, and stars stay in the browser.

## Files

| Path | What it is |
|---|---|
| `shell.html` | The page: markup, styles and the script that renders the data. Two placeholders take the data. |
| `build.py` | Inlines a data folder into the shell. `--data <dir>` (default `monitor/data`), `--out <file>` (default `monitor/web/build/monitor.html`), `--shell <file>`. |
| `serve.py` | Serves the built page and the comment and star API. |
| `tools/import_payload.py` | Turns the payload of an audit run into a data folder. |
| `tools/import_page.py` | The inverse of `build.py`: splits a built page back into a shell and a data folder. |
| `tools/render_check.py` | Renders benchmark panels in headless Chrome and saves the text a visitor reads and a screenshot. |
| `tests/check_ui_rows.js` | Node test: every visible row of a built page reaches the DOM exactly once. |
| `tests/test_web.py` | Offline tests of `build.py`, the two importers and the server. |

## Data folder

`build.py` reads `<data>/benchmarks/*.json`, one benchmark per file, and, when it exists,
`<data>/candidates.json`, a shortlist (`monitor/audit/candidate_set.py` builds one from a
deployment's stars and comments). `monitor/data/README.md` describes the fields of a benchmark file
and the released snapshot, which holds no shortlist.

A benchmark's file name is its `name` with every run of characters other than ASCII letters and
digits replaced by `_`, cut at 60 characters, plus `.json`. The build inlines the benchmarks in the
order of these file names and refuses a file whose name does not match the `name` inside it; the
page sorts them for display. Without `candidates.json` the *Candidate set* tab says that the
shortlist has not been built.

To change the data, edit the files and build again. A new benchmark is a new file, named as above.

## From an audit run to a page

The page payload of an audit run is one JSON file: a list with one object per benchmark (`name`,
`rows`, and the other fields described in `monitor/data/README.md`). Two commands turn that
payload into a page:

```
python3 monitor/web/tools/import_payload.py --payload <audit_data.json> \
        [--candidates <candidate set json>] --out <data dir>
python3 monitor/web/build.py --data <data dir> --out <page.html>
```

`import_payload.py` writes one file per benchmark with the naming rule above. It stops before
writing anything when two benchmarks map to the same file name or to names that differ only in
case, removes benchmark files in `<data dir>/benchmarks/` that the payload does not hold, leaves
unchanged files untouched, and finally reads the folder back the way `build.py` does and checks
that it equals the payload. With `--candidates` it also writes the shortlist; without it an
existing `candidates.json` is kept and the script says so.

To publish the result as a new snapshot, point `--out` at `monitor/data` and commit the changed
files: one file per benchmark keeps the difference between two audit runs readable.

## Serving, comments and stars

```
python3 monitor/web/serve.py [--port 8777] [--bind 127.0.0.1] [--page <page.html>]
                             [--comments <file>] [--stars <file>] [--prefix /review]

GET  /api/comments            every comment, for the page to render
POST /api/comments            leave one
POST /api/comments/resolve    mark one handled, or reopen it
GET  /api/stars               the starred benchmarks and methods
POST /api/stars               replace them
```

Comments are kept in one JSON file and stars in another: by default `monitor/data/comments.json`
and `monitor/data/stars.json`, which `monitor/data/.gitignore` keeps out of the repository because
they hold what readers typed and the names they gave. A store that does not exist is created empty
when the server starts. The server reads the stores on every request, so a hand edit takes effect
at once; no endpoint edits or deletes a comment. While a store exists but cannot be read as JSON,
the server refuses to save to it (the page then shows comments as unavailable) and never
overwrites it.

A comment is anchored by benchmark name, method name and source paper, never by the row's position
on the page or by its score, so it stays on its row when a new audit adds rows or corrects the
number. Comments and stars refer to a benchmark by its exact name, so renaming a benchmark detaches
them. A commenter types a name once and the browser remembers it; the `PEOPLE` list in `shell.html`
can hold names to offer as one-click choices and is empty by default.

The server has no authentication. Anyone who can reach it can comment, resolve or reopen any
comment, and replace the whole star set. It caps a comment at 4,000 characters, a request at 64 KB
and the store at 5,000 comments, rejects a negative `Content-Length`, and accepts at most 20 new
comments a minute from one client address (behind a reverse proxy every request comes from the
proxy's address, so all readers share that limit). It binds to the loopback address by default: to
publish the page, put a reverse proxy with access control in front of it rather than binding the
server to a public address. It answers with the page and the API only, never with other files from
the page's folder.

### Under a path prefix

The page calls the API with addresses relative to its own, so under a prefix it must be opened with
a trailing slash (`/review/`, not `/review`). The server recognises API requests by the
`/api/comments` or `/api/stars` at the end of their path, so the API works whether or not the proxy
strips the prefix. The page itself is served for `/`, for paths ending in the value of `--prefix`,
and for paths ending in `index.html` or in the page's file name.

## Importing a built page

```
python3 monitor/web/tools/import_page.py <page.html> [--shell <file>] [--data <dir>]
```

This splits a built page into a shell and a data folder, for a page that was changed by a tool
working on the built file. It removes the files of benchmarks the page no longer holds (and
`candidates.json` when the page has no candidate set) and checks that what it wrote builds back to
the page byte for byte. By default it overwrites `monitor/web/shell.html` and `monitor/data`, so
commit first and read the diff afterwards.

## Checks

```
python3 monitor/web/tests/test_web.py
node monitor/web/tests/check_ui_rows.js monitor/web/build/monitor.html
python3 monitor/web/tools/render_check.py monitor/web/build/monitor.html monitor/web/render_out BRIGHT CRAG
```

`test_web.py` needs nothing but Python: it builds a page from a small synthetic data folder, runs
both importers, and exercises the server on a loopback port with temporary stores.

`check_ui_rows.js` needs Node. It runs the page's own script against a stub document, walks every
tab of every benchmark in both views, and fails when a visible row is missing or rendered twice.

`render_check.py` needs Chrome (`$CHROME`, default `/usr/bin/google-chrome`). A name matches a
benchmark's short name, its full name or the start of its full name; a name prefixed with `cand:`
opens the benchmark in the *Candidate set* tab of a page built with a shortlist. For each name it writes
`<outdir>/text_<name>.txt`, the text of every tab in its default state and again with the folded
unverified and refuted rows opened and the first row's evidence drawer open, and
`<outdir>/shot_<name>.png`, the default view. A name the page does not hold, or a script error on
the page, gives exit status 1. It loads a local copy of the page, so nothing is sent to a server.

## The released snapshot and the paper

`monitor/data` is the snapshot of 2026-11-25. It is later than the corpus counts printed in the
paper (562 benchmarks, 556 of them from the automated collection, with 14,215 result records): it
also holds one benchmark added afterwards and the rows added by later row checks. `monitor/data/README.md` lists
each count of the snapshot beside the paper's and gives the reason for every difference.
