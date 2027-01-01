### Tier 0 - şablon (ilaç+bölüm)

| data     | model               | mode          |   n_q |   dim |   hit@1 |   hit@5 |   hit@5_len |   mrr@10 |   mrr@10_len |   ndcg@10 |   wrong_drug_top1 |   unrelated_drug_top1 |   unrelated_ingredient_top1 |   wrong_section_top1 |   noise_chars@5 |   detect_ok |
|:---------|:--------------------|:--------------|------:|------:|--------:|--------:|------------:|---------:|-------------:|----------:|------------------:|----------------------:|----------------------------:|---------------------:|----------------:|------------:|
| clean_v1 | tfidf-char-baseline | sparse        |   220 |     0 |   0.118 |   0.591 |       0.591 |    0.313 |        0.313 |     0.378 |             0.236 |                 0.236 |                       0.086 |                0.645 |           0.849 |           1 |
| clean_v1 | tfidf-char-baseline | sparse+filtre |   220 |     0 |   0.123 |   0.686 |       0.686 |    0.357 |        0.357 |     0.458 |             0.168 |                 0.168 |                       0     |                0.709 |           0.814 |           1 |

### Tier 1 - ALTIN (elle yazılmış)

| data     | model               | mode          |   n_q |   dim |   hit@1 |   hit@5 |   hit@5_len |   mrr@10 |   mrr@10_len |   ndcg@10 |   wrong_drug_top1 |   unrelated_drug_top1 |   unrelated_ingredient_top1 |   dose_sibling_top1 |   noise_chars@5 |   detect_ok |   abst_auroc |   abst_auroc_named |   abst_reject@ans90 |
|:---------|:--------------------|:--------------|------:|------:|--------:|--------:|------------:|---------:|-------------:|----------:|------------------:|----------------------:|----------------------------:|--------------------:|----------------:|------------:|-------------:|-------------------:|--------------------:|
| clean_v1 | tfidf-char-baseline | sparse        |    58 |     0 |   0.276 |   0.707 |       0.707 |    0.454 |        0.466 |     0.544 |             0.103 |                 0.052 |                       0.034 |                 0.2 |           0.792 |           1 |        0.649 |              0.497 |               0.125 |
| clean_v1 | tfidf-char-baseline | sparse+filtre |    58 |     0 |   0.31  |   0.741 |       0.741 |    0.508 |        0.51  |     0.613 |             0     |                 0     |                       0     |                 0   |           0.813 |           1 |        0.649 |              0.497 |               0.125 |

### Tier 2 - çoklu ilaç

| data     | model               | mode          |   n_q |   dim |   cover_all@5 |   cover_any@5 |   detect_ok |
|:---------|:--------------------|:--------------|------:|------:|--------------:|--------------:|------------:|
| clean_v1 | tfidf-char-baseline | sparse        |    40 |     0 |         0.05  |         0.825 |       0.975 |
| clean_v1 | tfidf-char-baseline | sparse+filtre |    40 |     0 |         0.125 |         0.8   |       0.975 |

