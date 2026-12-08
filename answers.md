GitHub: <repository link>
Commit: <commit hash>

## 1. AUC and ranks

AUC is the share of (owner, non-owner) pairs in which the owner has the higher cosine. Each comparison uses only the order of two scores. Any increasing transformation of cosine keeps every order, so AUC is unchanged.

A value-based statistic is the Brier score of a calibrated probability of owning, from a logistic fit of past ownership on cosine. It tells the bank how many investors on a call list will buy, which sizes the book. It misleads when owners are rare, 3 to 22 of 200 here: predicting near zero for everyone already scores well.

## 2. Objective

Over 15-number vectors xᵢ and yₛ, minimise

Σᵢₛ (1 + Rᵢₛ)(pᵢₛ − xᵢ·yₛ)² + 10 (Σ‖xᵢ‖² + Σ‖yₛ‖²),

with Rᵢₛ the number of 2025 quarters investor i reported stock s, and pᵢₛ = 1 if Rᵢₛ > 0. Stock vectors are then centred. Stocks with under 3 holders get yₛ from ridge regression on text. d16 is a rule: log(1 + listings owned) against a listing flag.

A missing position is a 0 with the lowest weight: weak evidence of no interest. 16 dimensions cover style and sector but lose small niche groups.

## 3. Same vector for every stock

Yes. With one stock vector v, every listing ranks investors the same way, by cos(mᵢ, v). That one ranking can still put active buyers of new listings first. In my November backtest it scored 0.879, against 0.896 for the full model.

On Test 2, cos(i,A) + cos(j,B) equals cos(i,B) + cos(j,A) in every comparison. All comparisons tie, so the score is exactly 0.5.

A high Test 1 can come from investor activity alone, with no company fit. Test 2 measures fit: my model scored 0.706 and 0.813 in the two folds.

## 4. Other decisions

1. Follow-on offerings and block trades. A seller needs buyers within days. Investors close to the stock are likely bidders. Evidence wanted: rank investors before past follow-ons and compare with who reported new positions after each deal.
2. Crowding risk. Investors with close vectors own the same stocks, so one forced seller hurts all of them, as Haldane found for banks in 2008. Evidence wanted: return correlation and joint drawdowns of high-overlap fund pairs in past stress periods, such as March 2020.

## 5. Reported positions

1. A 13F lists long positions at quarter end only. A position hedged with a short or a swap looks like interest. A trade opened and closed within the quarter is missing.
2. In an IPO, the bank decides allocations. A fund may receive shares it did not seek, or receive none of an order it placed. Ownership then reflects allocation more than demand.

Additional evidence: a randomised pilot. Call a random half of the top-ranked investors for one listing and compare participation with the other half. This separates investors the call persuades from those who would buy anyway.

## 6. Widespread adoption

The tool's own advantage would shrink. Every bank would run similar models on the same public 13F data and produce the same call lists. The edge would move to private data each bank has alone: order books, roadshow feedback and relationships. Banks with more of that data would gain most.

Investors every model ranks first would get more calls than they can take, and could demand better allocations. Investors ranked low would be left for banks that look there. Companies could write prospectuses to resemble favoured profiles, as web pages stuffed keywords once ranking rules were public.
