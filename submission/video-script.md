# PawMatch — 3-minute demo video storyboard

**Purpose:** Kaggle "AI Fur Good" Media Gallery video (≤3:00, YouTube). Judges screen videos to pick the Top 100 before scoring, so the first 15 seconds must prove the system really runs — no logo intro, no slides first.

**Rules for the shoot**

- Record the real deployed demo in a browser, full screen, 1080p. No mock-ups, no sped-up fake clicks. If a step fails on camera, fix it and re-record; do not edit around a broken flow.
- Keep the demo's **"sponsorships are simulated"** banner visible whenever sponsorship is on screen, and add a persistent lower-third overlay: `Demo — sponsorships simulated, no real money moves` from 0:35 to the end.
- Narration is English, plain and unhurried (~140 words/minute; script below is 365 words for 3:00 with pauses for clicks).
- Show the URL bar at the start and end so judges can see it is a live site.
- Captions on (YouTube auto-captions corrected by hand). No background music louder than −25 dB under narration; music is optional, clarity is not.
- Before recording: clear local storage so streak/boosts start at zero, then do one dry run. Prepare a second tab with the Kaggle notebook and a third with `ml/metrics.json` / the repo.

## Storyboard (second by second)

| Time | Shot / on-screen action | Narration (English) | Overlay text |
|---|---|---|---|
| 0:00–0:05 | Browser already open on the live PawMatch home page, URL bar visible. Cursor scrolls slowly over pet cards sorted by neglect risk. **System visibly running from frame one.** | "This is PawMatch, running live. Every pet here is ranked by one number: neglect risk." | `PawMatch — live demo` |
| 0:05–0:15 | Zoom/highlight the top card's risk bar (e.g. "Neglect risk 95% — Very high"). Scroll to a low-risk card for contrast, then back to top. | "A model trained on 14,993 real PetFinder.my adoption profiles predicts which pets will wait over a month — or never be adopted. Highest risk first." | `14,993 real profiles · highest risk first` |
| 0:15–0:30 | Slow scroll through several cards; hover risk bars and labels. Point at age/photo details on one card. | "Half the pets in the data waited 31 days or more. Older animals, certain breeds, and listings with one photo and two lines of text get passed over. Attention usually flows to the cutest pets. PawMatch reverses that." | `49.7% waited 31+ days` |
| 0:30–0:45 | Click **⭐ Daily pet**. The sponsor dialog opens for a highest-risk-quartile pet. Keep the simulated-checkout notice in frame; pause on it. | "Each day, the Daily Pet spotlights one animal from the highest-risk group — one clear action for repeat visitors. In this demo, sponsorship is simulated, and labelled as such. No real money moves." | `⚠️ Demo — sponsorships simulated` |
| 0:45–1:05 | In the dialog, choose an amount (e.g. $10). Read the split line on screen: exposure vs. shelter supplies, boost points. Confirm the sponsorship. Card updates with `+boost`; raised total and streak update. | "A sponsor gives a few dollars. Seventy percent funds promoted exposure for that exact pet, weighted by its risk. Thirty percent goes to its shelter for supplies. Watch the boost land on the card, and the streak start." | `70% exposure · 30% shelter supplies` |
| 1:05–1:20 | Click **Share** on the same pet; show the share sheet or copied text with the pet's name and risk percentage. | "Sharing carries the pet's name and its risk score — supporters become the distribution. That is the fundraising loop: find the overlooked pet, fund its exposure, spread the word." | `Share = distribution` |
| 1:20–1:40 | Scroll to the "How it works / money flow" section. Trace the three steps with the cursor: sponsor → exposure boost → shelter payout with receipt. | "In production, the supporter pays through a licensed payment provider, which holds and settles the funds. PawMatch never holds money. The shelter share is paid to a verified account, against a public receipt." | `Provider holds funds — PawMatch never does` |
| 1:40–2:05 | Switch to the Kaggle notebook tab. Scroll: data load, target definition, 5-fold CV, metrics table, permutation importance. Then flash `ml/metrics.json`. | "The science is in the public notebook. Target: waiting 31-plus days. Stratified five-fold cross-validation. Gradient boosting scores AUC 0.698; the logistic model we ship scores 0.654. Age, breed, photo count and description length drive the predictions — and two of those are fixable." | `AUC 0.698 boosting · 0.654 shipped logistic` |
| 2:05–2:25 | Back to the demo. Open browser dev tools Network tab briefly (optional but powerful), reload, show only static files loading; or show the model/metrics section on the page. | "Why ship the weaker model? It exports to a tiny weights file and runs in your browser. Inference costs zero dollars per thousand users. Static hosting only, no paid APIs — that is our Budget Deployment design." | `Inference $0 / 1,000 users · static hosting` |
| 2:25–2:45 | Show cost/metrics section or a single clean slide: cost per 1,000 users vs. illustrative fundraising, assumptions visible. Do not hide the word "illustrative". | "Under explicit, illustrative assumptions — two percent of a thousand monthly users giving five dollars — that is a hundred dollars raised against roughly fifty cents of hosting. The unknowns are conversion and impact, and both need a live pilot. We would rather say that than invent results." | `Illustrative assumptions — pilot needed` |
| 2:45–3:00 | Return to the top of the live demo, highest-risk pet in frame, URL bar visible. End on the pet card, not a logo. | "PawMatch: a near-zero-cost model pointing small money and attention at the animals most likely to be forgotten — and showing its working. Link below. Thank you." | `TODO_DEMO_URL · Code + notebook linked below` |

## Shot checklist before upload

- [ ] First 15 s: live site, real scrolling/clicking, risk ranking visible — no intro card.
- [ ] "Simulated" label visible on screen during every sponsorship moment, plus the persistent lower-third from 0:35.
- [ ] One full sponsor flow completed on camera (amount → split → confirm → boost/streak update).
- [ ] Notebook shown with real metrics (AUC 0.654 / 0.698, base rate 49.7%) — refresh numbers if the final run changes them, and re-record that segment.
- [ ] Cost claim shown with its assumptions and the word "illustrative".
- [ ] No claim of a PetFinder.my/shelter partnership; no real-payment implication.
- [ ] Total runtime ≤3:00; captions corrected; title e.g. `PawMatch — sponsor the pets most likely to be overlooked (AI Fur Good demo)`.
- [ ] Description contains demo, notebook, and repo links (replace TODOs); pin a comment repeating that sponsorships in the demo are simulated.
