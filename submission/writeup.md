# PawMatch — sponsor the pets most likely to be overlooked

*Kaggle PetFinder.my "AI Fur Good" · Main Track + Budget Deployment*
*Word count: 1,440 words by `wc -w` (limit 1,500) · Demo: https://xiaoyao-888-coder.github.io/pawmatch/ · Video: TODO_VIDEO_URL · Code: https://github.com/xiaoyao-888-coder/pawmatch*

> **TODO before submitting:** replace the remaining `TODO_VIDEO_URL` link and recount words. Metrics below are from the 2026-12-19 run in `ml/metrics.json`; refresh if retrained.

## The problem

Some shelter pets are adopted in days. Others wait months, or never find a home — not necessarily because they would make worse companions, but because they are older, a less fashionable breed, or their listing has one blurry photo and two lines of text. In the PetFinder.my starter data, **49.7% of 14,993 labelled profiles waited 31+ days or were never adopted**. Fundraising and attention usually flow to the most photogenic animals first, which is the opposite of where help is scarcest. PawMatch asks a simple question: can a cheap model find the pets history says will be passed over, and can small sponsorships be directed at exactly those pets?

## The solution

PawMatch is a static web app that ranks pets by **neglect risk** — the modelled probability of waiting 31+ days or never being adopted — highest risk first. Each card shows the risk score in plain language, so a visitor immediately sees *why* this pet is at the top. From there a visitor can:

- **Sponsor a pet** with a small one-off amount, which converts into a risk-weighted exposure boost plus shelter supplies funding (below);
- open the **Daily Pet**, drawn deterministically from the highest-risk quartile, giving repeat visitors one clear action per day;
- **share a card** naming the pet and its risk, turning supporters into distribution;
- build a **support streak**, rewarding return visits rather than one-off clicks.

The model runs **in the visitor's browser** from a small exported weights file. There is no inference server and no paid API in the loop, which is the core of our Budget Deployment claim: the intelligence is real, but serving it costs almost nothing.

## Who pays, and where the money goes

The payer is an ordinary supporter — someone who may not be able to adopt, but can give a few dollars. That is a deliberately low bar: adoption is a big commitment; sponsoring exposure for one named pet is not.

Production money path, by design:

1. The supporter pays through a licensed payment provider's checkout (card/e-wallet). **The payment provider holds and settles the funds; PawMatch never holds money.**
2. Of the net amount after provider fees, **70% funds promoted exposure for that specific pet** — promoted placement and share-card distribution, weighted by neglect risk so higher-risk pets get more lift per dollar.
3. **30% is paid out by the provider to the verified shelter/rescuer** for supplies, against a public receipt.
4. The boost, split, and receipt are shown on the pet's page, so a sponsor can see what their money did.

We claim no partnership with PetFinder.my or any shelter today; this is the integration design a partner would adopt, not a live arrangement.

## What is real, and what is simulated

**Real:** the dataset, the trained models and cross-validated metrics, the browser-side inference, risk ranking, daily-pet selection, boost maths, share text, and streak logic — all covered by automated tests.

**Simulated in this demo, and labelled as such in the UI:** sponsorship checkout (no real payment is taken), the raised-total counter, and boost persistence (browser local storage, not a server ledger). Sample pets are historical starter profiles with gradient avatars, not live listings. We do not scrape petfinder.my.

## ML method and validation

Target: `AdoptionSpeed >= 3` (waits 31+ days or never adopted), base rate **49.7%**. Features are the tabular profile fields plus engineered signals: log/binned age, fee and photo count, photo×age interaction, care-status sums, breed/colour combinations, description sentiment-lexicon rates, and smoothed target encodings (breed, state, breed×colour, rescuer) fitted strictly inside CV folds with inner out-of-fold encoding for training rows, so no label leaks into its own feature. We compare two models under **stratified 5-fold cross-validation** on all 14,993 rows, reporting out-of-fold metrics:

| Model | AUC (neglect risk) | Log loss | Accuracy @0.5 |
|---|---|---|---|
| Logistic regression (ships in browser) | 0.718 | 0.615 | 0.656 |
| Histogram gradient boosting (offline reference) | 0.747 | 0.594 | 0.681 |

Permutation importance is led by rescuer history, then age, photo count and description sentiment. Photo count and description quality matter because they are *fixable*; that is part of the product argument. Honest caveat: much of the gain over our first baseline (AUC 0.654/0.698) comes from rescuer identity, which is legitimate for repeat rescuers with history but not for brand-new ones — under GroupKFold by rescuer (unseen-rescuer evaluation) both models score AUC ≈0.68, and we report both numbers.

We ship the weaker logistic model on purpose: it exports to a tiny JSON of weights, runs client-side at zero marginal cost, and is easy to audit. Tests check that browser scores stay in (0, 1) and that their ranking correlates with the boosting reference (Spearman > 0.5 required). The boosting model also gives a multiclass view (log loss 1.240, accuracy 0.463) in the notebook. Honestly stated: this is useful ranking signal, not clairvoyance, and we do not claim otherwise.

Calibration and slices (out-of-fold, `ml/phase3_analysis.py`): the shipped model's probabilities are already well calibrated — ECE 0.012, Brier 0.214 vs 0.250 for base-rate-only — and honestly nested Platt/isotonic calibration did not improve Brier or log loss, so none is shipped. Ranking is balanced across dogs (AUC 0.718) and cats (0.712), but weakest for no-photo listings (0.635, n=341; correctly rated high-risk on average, poorly ranked within the group) and 3–5-month-olds (0.677). An offline coverage simulation asks: promoting 10% of listings, what share of truly long-waiting pets is covered? Random 10.0%, file-order (first-come proxy) 9.5%, risk-weighted sampling 11.4%, deterministic top-K by risk 16.8% at 83.5% precision — hence the site ranks highest-risk first. This simulates coverage of historical labels only; it does not show exposure shortens waits.

## Cost per 1,000 users vs. expected fundraising

Explicit, illustrative assumptions — not measurements:

- **Inference:** $0. The model runs in the browser; there is no per-request server or API cost.
- **Hosting:** static files only. On a free static tier, ~$0/month at demo scale; even a paid $5/month static plan serving 10,000 monthly users is **$0.50 per 1,000 users**.
- **Fundraising scenario:** if 2% of 1,000 monthly active users sponsor an average of $5, gross sponsorships are **$100 per 1,000 users per month** (0.5% conversion → $25; 5% → $250). Provider fees (illustratively ~3% plus a fixed per-transaction fee) come out before the 70/30 split.

So under these assumptions, running cost is roughly two orders of magnitude below gross funds raised, and — unlike an LLM-API design — cost does not grow with every page view. The real unknowns are conversion rate and whether exposure actually shortens waits; both need a live pilot, and we say so rather than inventing results.

## Anti-abuse

Money-adjacent systems get gamed, so the production design requires: only **payment-verified** sponsorships create boosts (free clicks never move rankings); rate and velocity limits per account, payment instrument, pet, and IP/device; **diminishing, capped boosts** so no pet can be bought to the top indefinitely; chargeback clawback of boosts; payout only to **verified shelter/rescuer accounts** with public receipts; duplicate-listing checks; and anomaly review before large payouts. The demo's local-storage boosts are explicitly not this system — a server-side ledger is required before real money moves.

## Limitations

The data is historical and may not reflect today's listings or adopter behaviour. The model finds correlations, not causes: boosting exposure for high-risk pets is a hypothesis that needs an A/B test against adoption time, not a proven effect. Age and breed drive predictions, so risk must only ever be used to *direct help toward* a pet, never to label it undesirable or suppress it. Listing features like description length can be gamed once known. Calibration and age/type/fee/photo slices are reported above, but photo-content features and slices by shelter or region are not yet covered. Finally, without a shelter/platform partner, PawMatch cannot list live pets or settle real payments.

## Roadmap

1. Refresh final metrics on official starter data; extend slices (shelter/region) and add photo-content features.
2. Server-side sponsorship ledger, provider sandbox checkout, verified-shelter payouts with receipts.
3. A small shelter pilot with an A/B test: does risk-weighted exposure shorten time-to-adoption?
4. Listing-quality coaching (photo/description prompts) using the fixable features the model surfaces.
5. Accessibility and localisation pass; embeddable widget for partner sites.

PawMatch's bet is modest and testable: a near-zero-cost model can point small amounts of money and attention at the animals most likely to be forgotten — and show its working while doing so.
