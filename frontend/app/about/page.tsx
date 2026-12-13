export default function About() {
  return (
    <article className="prose max-w-3xl">
      <h1 className="text-3xl font-bold tracking-tight">How Sonora works</h1>
      <ol className="mt-6 list-decimal space-y-3 pl-6 text-slate-700">
        <li><b>Candidates.</b> Songs are gathered from co-listening neighbours (listeners who played your songs also played these), trained collaborative-filtering models, and audio/tag similarity.</li>
        <li><b>Scoring.</b> Depending on the method you pick: a calibrated hybrid with personalised PageRank, item-to-item co-listening, matrix factorisation (ALS), EASE, or a learned LightGBM ranker that combines all signals.</li>
        <li><b>Product rules.</b> Skipped and already-seen songs are removed, duplicate recordings collapsed, mood filters and artist limits applied, and an optional time budget respected.</li>
        <li><b>Variety.</b> Maximal marginal relevance trades a little relevance for less repetition.</li>
        <li><b>Explanation.</b> Each card shows the evidence behind its score.</li>
      </ol>
      <p className="mt-6 text-slate-700">
        All accuracy and latency figures in the project README come from committed evaluation scripts over held-out listeners. They are offline estimates, not live customer outcomes.
      </p>
      {process.env.NEXT_PUBLIC_REPO_URL && (
        <p className="mt-4"><a className="text-violet-600 underline" href={process.env.NEXT_PUBLIC_REPO_URL} target="_blank" rel="noreferrer">Source code and evaluation</a></p>
      )}
    </article>
  );
}
