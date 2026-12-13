"""Register trained models as API strategies when their files are present."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from music.serving.strategies import ScoreVectorStrategy, Strategy, select

DESCRIPTIONS = {
    'als': ('Matrix factorisation (implicit ALS); your songs are folded in without retraining.',
            'Listeners with tastes like yours play this (matrix factorisation).'),
    'ease': ('EASE item-to-item model learned in closed form from co-listening.',
             'Strongly associated with your songs in listening histories (EASE).'),
    'bpr': ('Bayesian Personalised Ranking embeddings.', 'Close to your songs in the learned taste space (BPR).'),
}


class LTRStrategy(Strategy):
    name = 'ltr'
    description = 'Learned LightGBM ranker over co-listening, ALS, EASE, BPR, audio/tag and popularity signals.'

    def __init__(self, model):
        self.model = model

    def recommend(self, engine, request):
        positions = [engine.index.positions[k] for k in request.basket if k in engine.index.positions]
        if not positions:
            return []
        candidates, scores, X = self.model.rank(positions)
        if len(scores) == 0:
            return []
        from music.models.ltr import FEATURES
        shown = {f: FEATURES.index(f) for f in ('colisten', 'als', 'ease', 'content')}
        low = float(scores.min())
        ranked = [(float(s - low + 1e-6), engine.id_list[c], {'ltr': float(s), **{f: float(row[i]) for f, i in shown.items()}})
                  for c, s, row in zip(candidates, scores, X)]

        def explain(key, signals):
            parts = []
            if signals.get('colisten', 0) > 0: parts.append('shared listeners')
            if signals.get('ease', 0) > 0: parts.append('a strong co-listening association')
            if signals.get('content', 0) > .75: parts.append('a similar sound')
            return 'Ranked by a learned model weighing ' + (', '.join(parts) or 'all available evidence') + '.'
        return select(engine, ranked, request, explain)


def register_models(state) -> list[str]:
    from music.models.ltr import CandidateFeatures, LTRModel, load_cf_models
    bundle = Path(state.settings.bundle_dir)
    if not (bundle / 'models').exists():
        raise FileNotFoundError(f'{bundle / "models"} (run `python -m music.models.train`)')
    models = load_cf_models(bundle)
    for name, model in models.items():
        description, explanation = DESCRIPTIONS[name]
        state.registry.add(ScoreVectorStrategy(name, description, model.score, explanation))
    ltr_path = bundle / 'models' / 'ltr.txt'
    if ltr_path.exists():
        import lightgbm as lgb
        booster = lgb.Booster(model_file=str(ltr_path))
        state.registry.add(LTRStrategy(LTRModel(booster, CandidateFeatures(state.engine, models, np.asarray(state.listeners)))))
    state.extras['models'] = sorted(models) + (['ltr'] if ltr_path.exists() else [])
    return state.extras['models']
