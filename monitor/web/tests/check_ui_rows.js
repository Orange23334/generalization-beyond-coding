// Every row the filters leave visible must reach the DOM exactly once. A rule that FOLDS rows is
// one typo from a rule that DROPS them, and a dropped row is invisible by construction.
//
// Rows render one metric group at a time, so one panel() does not hold them all. The test walks
// every tab of every benchmark: the union must cover every visible row, and no id may repeat
// inside a tab. It runs the page's own script against a stub DOM, in both views (the audit view
// and the candidate set), and needs no browser and no network.
//
//     node monitor/web/tests/check_ui_rows.js <built page.html>
//
// Exit status 0 when every row is rendered once, 1 otherwise.
const fs = require('fs');
const page = process.argv[2];
if (!page) { console.error('usage: node check_ui_rows.js <built page.html>'); process.exit(2); }
let src = fs.readFileSync(page, 'utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
const mk = () => ({ innerHTML: "", textContent: "", className: "", dataset: {}, hidden: false,
  setAttribute() {}, appendChild() {}, querySelectorAll: () => [], querySelector: () => null,
  classList: { toggle() {} }, addEventListener() {}, closest: () => ({ dataset: {} }) });
const store = {};
global.document = { querySelector: s => store[s] || (store[s] = mk()), createElement: mk,
                    querySelectorAll: () => [] };
global.window = global;
global.localStorage = { getItem: () => null, setItem: () => {} };
global.fetch = () => Promise.reject(new Error('no server'));
global.alert = () => {};
// The page's last statement loads comments and stars and then renders. The test renders by
// itself, so that statement is cut; if the page no longer ends this way the test must be updated
// rather than run against a page that also renders on its own.
const START = /Promise\.all\(\[cmtLoad\(\), loadStars\(\)\]\)\.then\(\(\) => \{[\s\S]*?\}\);\s*$/;
if (!START.test(src)) { console.error('the page script does not end with the expected start-up call'); process.exit(2); }
src = src.replace(START, '');

const f = new Function(src + `
  const out = {};
  for (const view of ["audit", "cand"]) {
    V = VIEWS[view];
    const D = V.data();
    let miss = [], tot = 0, rendered = 0, err = [];
    for (let i = 0; i < D.length; i++) {
      V.cur = i; curMetric = null;
      const want = visible(D[i].rows).length;
      const seen = new Set();
      let metrics = [null];
      try {
        panel();
        const h0 = document.querySelector(V.panel).innerHTML;
        const found = [...h0.matchAll(/data-metric="([^"]*)"/g)].map(m => m[1]);
        if (found.length) metrics = found;
        for (const m of metrics) {
          curMetric = m; panel();
          const h = document.querySelector(V.panel).innerHTML;
          const ids = h.match(/data-id="[^"]+"/g) || [];
          if (new Set(ids).size !== ids.length) miss.push([D[i].short, "duplicate ids in", m]);
          ids.forEach(x => seen.add(m + "|" + x));
        }
      } catch (e) { err.push([D[i].short, e.message]); continue; }
      tot += want; rendered += seen.size;
      if (seen.size !== want) miss.push([D[i].short, "visible " + want, "rendered " + seen.size,
                                         metrics.length + " tabs"]);
    }
    out[view] = { n: D.length, miss, tot, rendered, err };
  }
  return out;
`);
const res = f();
let bad = 0;
for (const view of Object.keys(res)) {
  const r = res[view];
  console.log(`${view}: ${r.n} benchmarks · visible ${r.tot} · rendered across tabs ${r.rendered} · mismatched ${r.miss.length} · errors ${r.err.length}`);
  r.miss.slice(0, 6).forEach(x => console.log('  ', ...x));
  r.err.slice(0, 4).forEach(x => console.log('  ERROR', x[0], '::', x[1]));
  bad += r.miss.length + r.err.length;
}
process.exit(bad ? 1 : 0);
