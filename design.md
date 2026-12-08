# Design: investors and stocks in one 16-number space

## 1. Idea

Investors and stocks form a bipartite graph, with an edge per reported 13F position. Factorising its adjacency matrix puts investors and stocks in one space. This is the Tesco idea of embedding products and customers together, with portfolios as baskets.

- d1 to d15: implicit-feedback matrix factorisation of holdings.
- d16: an explicit axis for appetite for new listings.
- Stocks with too few holders get d1 to d15 from their SEC filing text.

## 2. Data and cutoffs

- Holdings: rows with `filing_date` on or before 2 March 2026. The last December report was filed on 27 February.
- Text: 300 words of business description from EDGAR, for all 197 stocks. Established stocks: latest 10-K or 20-F filed before 1 July 2025. Listings: last S-1/A or F-1/A filed before the listing date.
- Cleaning: boilerplate sentences dropped, company name and ticker replaced by "the Company", SIC description added in front.
- Model: `all-mpnet-base-v2` at the pinned revision, run locally on filing text only.
- `make_vectors.py` has no random step, so rebuilding gives identical tables.

## 3. Holdings matrix

R(i, s) counts the 2025 quarters in which investor i reported stock s, from 0 to 4. Halving the weight of older quarters changed Test 3 by under 0.005, so I kept the plain count.

## 4. Factorisation (d1 to d15)

Weighted alternating least squares for implicit feedback (Hu, Koren and Volinsky, 2008):

- p(i, s) = 1 if R(i, s) > 0, else 0. Confidence c(i, s) = 1 + R(i, s).
- Minimise Σ c (p − xᵢ·yₛ)² + 10 (Σ‖xᵢ‖² + Σ‖yₛ‖²).

It starts from a truncated SVD, then does 15 closed-form sweeps. Test 3: 0.647, against 0.606 for a plain SVD.

**Centering.** Like PC1 in the 2022 portfolio PCA, the first factor is a market factor. I subtract the mean vector of well-held stocks from every stock. Without this, new listings point at megacap holders and August Test 1 drops from 0.744 to 0.512.

## 5. Stocks with no history

123 stocks have 3 or more holders: all 100 established stocks and 23 of the 2025 listings. The other 74, including all 44 from 2026, get d1 to d15 from text. A ridge regression (penalty 1) maps text embeddings to warm stock vectors.

Nearest established stocks: MiniMed to Boston Scientific, Fervo Energy to GE Vernova, Kardigan to Gilead.

## 6. Appetite axis (d16)

- Investor: log(1 + number of 2025 listings it reported), standardised and scaled to the mean length of d1 to d15.
- Stock: the listing flag (1 for any 2025 or 2026 listing), centred and scaled. The flag is public at the IPO.

Only 64 of 200 investors reported any 2025 listing, a trait apart from sector taste. Without the axis, November Test 1 falls from 0.896 to 0.736.

A share-of-portfolio version cut August Test 1 to 0.654. The count is zero when no listing is known, so the axis switches off.

## 7. Backtest

Each fold rebuilds the vectors from filings public at its decision date.

- August fold: decision 14 August 2025. 16 July to September listings, scored on September reports. d16 is empty here.
- November fold: decision 14 November 2025. 6 October to December listings, scored on December reports.
- Test 3: snapshots March and June 2025, outcomes 6 months later, 4 popularity groups.

| Version | T1 Aug | T2 Aug | T1 Nov | T2 Nov | T3 Mar | T3 Jun |
|---|---|---|---|---|---|---|
| Final | 0.744 | 0.706 | 0.896 | 0.813 | 0.647 | 0.650 |
| No appetite axis | 0.744 | 0.706 | 0.736 | 0.797 | 0.647 | 0.650 |
| No centering | 0.512 | 0.712 | 0.801 | 0.754 | 0.633 | 0.639 |
| No filing text | 0.500 | 0.500 | 0.834 | 0.500 | 0.646 | 0.650 |
| Plain SVD | 0.700 | 0.624 | 0.891 | 0.780 | 0.606 | 0.635 |
| Same vector, every stock | 0.743 | 0.500 | 0.879 | 0.500 | | |

One November listing moves Test 1 by 0.05+, so I ignored gaps under 0.02. gte-base, e5-large-v2 and ridge penalties of 0.1 to 10 were within 0.03, except on November Test 2.

## 8. Why 16 dimensions

16 is the cap. ALS rank varied, d16 kept:

| Total dimensions | 4 | 8 | 12 | 16 |
|---|---|---|---|---|
| Test 3, mean of folds | 0.619 | 0.636 | 0.643 | 0.649 |
| Test 2, August | 0.681 | 0.711 | 0.722 | 0.706 |

Test 3 rises at every step. Test 2 is flat from 8 up. The ALS penalty limits overfitting, so the model uses all 16.
