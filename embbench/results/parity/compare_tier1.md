# Model karşılaştırması: Tier 1

## hit@1  (n=58 soru, referans: bge-m3/dense [B_embed_text], yüksek iyi)

| yapılandırma | ortalama | %95 aralık | referansa fark | fark %95 aralık | anlamlı mı |
|:--|--:|:--:|--:|:--:|:--:|
| bge-m3/hybrid+tani [A_text] | 0.759 | [0.638, 0.862] | +0.069 | [-0.052, +0.190] | hayır |
| bge-m3/hybrid+tani [B_embed_text] | 0.759 | [0.638, 0.862] | +0.069 | [+0.017, +0.138] | evet, daha iyi |
| bge-m3/hybrid [B_embed_text] | 0.759 | [0.638, 0.862] | +0.069 | [+0.017, +0.138] | evet, daha iyi |
| bge-m3/dense+tani [A_text] | 0.724 | [0.603, 0.845] | +0.034 | [-0.069, +0.138] | hayır |
| bge-m3/dense+tani [B_embed_text] | 0.707 | [0.586, 0.828] | +0.017 | [+0.000, +0.052] | hayır |
| multilingual-e5-large/dense+tani [B_embed_text] | 0.707 | [0.586, 0.828] | +0.017 | [-0.086, +0.138] | hayır |
| multilingual-e5-large/dense [B_embed_text] | 0.707 | [0.586, 0.828] | +0.017 | [-0.086, +0.138] | hayır |
| mursit-large-tr-retrieval/dense+tani [B_embed_text] | 0.707 | [0.586, 0.810] | +0.017 | [-0.121, +0.155] | hayır |
| bge-m3/dense [B_embed_text] | 0.690 | [0.569, 0.810] | - | - | (referans) |
| bge-m3/hybrid [A_text] | 0.672 | [0.552, 0.793] | -0.017 | [-0.155, +0.121] | hayır |
| mursit-large-tr-retrieval/dense+tani [A_text] | 0.655 | [0.534, 0.776] | -0.034 | [-0.172, +0.103] | hayır |
| multilingual-e5-large/dense+tani [A_text] | 0.655 | [0.534, 0.776] | -0.034 | [-0.172, +0.103] | hayır |
| qwen3-embedding-0.6b/dense [B_embed_text] | 0.638 | [0.517, 0.759] | -0.052 | [-0.190, +0.086] | hayır |
| qwen3-embedding-0.6b/dense+tani [B_embed_text] | 0.638 | [0.517, 0.759] | -0.052 | [-0.190, +0.086] | hayır |
| multilingual-e5-large/dense [A_text] | 0.638 | [0.517, 0.759] | -0.052 | [-0.190, +0.086] | hayır |
| mursit-large-tr-retrieval/dense [B_embed_text] | 0.621 | [0.483, 0.741] | -0.069 | [-0.207, +0.069] | hayır |
| bge-m3/dense [A_text] | 0.603 | [0.483, 0.724] | -0.086 | [-0.207, +0.034] | hayır |
| mursit-large-tr-retrieval/dense [A_text] | 0.569 | [0.448, 0.690] | -0.121 | [-0.259, +0.017] | hayır |
| bge-m3/sparse [B_embed_text] | 0.569 | [0.448, 0.690] | -0.121 | [-0.259, +0.017] | hayır |
| bge-m3/sparse+tani [B_embed_text] | 0.569 | [0.448, 0.690] | -0.121 | [-0.259, +0.017] | hayır |
| qwen3-embedding-0.6b/dense+tani [A_text] | 0.569 | [0.431, 0.690] | -0.121 | [-0.259, +0.017] | hayır |
| qwen3-embedding-0.6b/dense [A_text] | 0.517 | [0.397, 0.655] | -0.172 | [-0.310, -0.034] | evet, daha kötü |
| bge-m3/sparse [A_text] | 0.431 | [0.310, 0.552] | -0.259 | [-0.397, -0.121] | evet, daha kötü |
| bge-m3/sparse+tani [A_text] | 0.431 | [0.310, 0.552] | -0.259 | [-0.397, -0.121] | evet, daha kötü |

## hit@5  (n=58 soru, referans: bge-m3/dense [B_embed_text], yüksek iyi)

| yapılandırma | ortalama | %95 aralık | referansa fark | fark %95 aralık | anlamlı mı |
|:--|--:|:--:|--:|:--:|:--:|
| bge-m3/hybrid+tani [B_embed_text] | 0.983 | [0.948, 1.000] | +0.017 | [+0.000, +0.052] | hayır |
| bge-m3/hybrid [B_embed_text] | 0.983 | [0.948, 1.000] | +0.017 | [+0.000, +0.052] | hayır |
| bge-m3/dense [B_embed_text] | 0.966 | [0.914, 1.000] | - | - | (referans) |
| bge-m3/dense+tani [B_embed_text] | 0.966 | [0.914, 1.000] | +0.000 | [+0.000, +0.000] | hayır |
| multilingual-e5-large/dense [B_embed_text] | 0.966 | [0.914, 1.000] | +0.000 | [-0.052, +0.052] | hayır |
| multilingual-e5-large/dense+tani [B_embed_text] | 0.966 | [0.914, 1.000] | +0.000 | [-0.052, +0.052] | hayır |
| bge-m3/dense+tani [A_text] | 0.914 | [0.845, 0.983] | -0.052 | [-0.121, +0.017] | hayır |
| bge-m3/dense [A_text] | 0.914 | [0.845, 0.983] | -0.052 | [-0.121, +0.017] | hayır |
| bge-m3/hybrid+tani [A_text] | 0.914 | [0.845, 0.983] | -0.052 | [-0.121, +0.017] | hayır |
| bge-m3/hybrid [A_text] | 0.914 | [0.845, 0.983] | -0.052 | [-0.121, +0.017] | hayır |
| multilingual-e5-large/dense+tani [A_text] | 0.914 | [0.845, 0.983] | -0.052 | [-0.121, +0.017] | hayır |
| multilingual-e5-large/dense [A_text] | 0.897 | [0.810, 0.966] | -0.069 | [-0.155, +0.017] | hayır |
| bge-m3/sparse+tani [B_embed_text] | 0.879 | [0.793, 0.948] | -0.086 | [-0.172, +0.000] | hayır |
| bge-m3/sparse [B_embed_text] | 0.879 | [0.793, 0.948] | -0.086 | [-0.172, +0.000] | hayır |
| mursit-large-tr-retrieval/dense+tani [B_embed_text] | 0.879 | [0.793, 0.948] | -0.086 | [-0.190, +0.017] | hayır |
| mursit-large-tr-retrieval/dense [B_embed_text] | 0.879 | [0.793, 0.948] | -0.086 | [-0.190, +0.017] | hayır |
| qwen3-embedding-0.6b/dense+tani [A_text] | 0.879 | [0.793, 0.966] | -0.086 | [-0.190, +0.017] | hayır |
| mursit-large-tr-retrieval/dense+tani [A_text] | 0.862 | [0.759, 0.948] | -0.103 | [-0.207, +0.000] | hayır |
| mursit-large-tr-retrieval/dense [A_text] | 0.845 | [0.741, 0.931] | -0.121 | [-0.224, -0.017] | evet, daha kötü |
| qwen3-embedding-0.6b/dense+tani [B_embed_text] | 0.845 | [0.741, 0.931] | -0.121 | [-0.207, -0.052] | evet, daha kötü |
| qwen3-embedding-0.6b/dense [A_text] | 0.828 | [0.724, 0.914] | -0.138 | [-0.259, -0.034] | evet, daha kötü |
| bge-m3/sparse+tani [A_text] | 0.828 | [0.724, 0.914] | -0.138 | [-0.241, -0.034] | evet, daha kötü |
| qwen3-embedding-0.6b/dense [B_embed_text] | 0.810 | [0.707, 0.897] | -0.155 | [-0.259, -0.069] | evet, daha kötü |
| bge-m3/sparse [A_text] | 0.741 | [0.621, 0.845] | -0.224 | [-0.345, -0.103] | evet, daha kötü |

## mrr@10  (n=58 soru, referans: bge-m3/dense [B_embed_text], yüksek iyi)

| yapılandırma | ortalama | %95 aralık | referansa fark | fark %95 aralık | anlamlı mı |
|:--|--:|:--:|--:|:--:|:--:|
| bge-m3/hybrid+tani [B_embed_text] | 0.854 | [0.781, 0.919] | +0.045 | [+0.014, +0.081] | evet, daha iyi |
| bge-m3/hybrid [B_embed_text] | 0.851 | [0.777, 0.917] | +0.042 | [+0.011, +0.078] | evet, daha iyi |
| bge-m3/hybrid+tani [A_text] | 0.826 | [0.739, 0.905] | +0.017 | [-0.063, +0.096] | hayır |
| bge-m3/dense+tani [B_embed_text] | 0.821 | [0.745, 0.893] | +0.012 | [+0.000, +0.032] | hayır |
| multilingual-e5-large/dense+tani [B_embed_text] | 0.820 | [0.744, 0.891] | +0.012 | [-0.052, +0.078] | hayır |
| multilingual-e5-large/dense [B_embed_text] | 0.817 | [0.740, 0.890] | +0.009 | [-0.055, +0.076] | hayır |
| bge-m3/dense+tani [A_text] | 0.810 | [0.721, 0.891] | +0.001 | [-0.073, +0.075] | hayır |
| bge-m3/dense [B_embed_text] | 0.809 | [0.730, 0.883] | - | - | (referans) |
| mursit-large-tr-retrieval/dense+tani [B_embed_text] | 0.784 | [0.691, 0.869] | -0.025 | [-0.126, +0.071] | hayır |
| multilingual-e5-large/dense+tani [A_text] | 0.780 | [0.695, 0.861] | -0.029 | [-0.118, +0.059] | hayır |
| bge-m3/hybrid [A_text] | 0.770 | [0.677, 0.858] | -0.038 | [-0.132, +0.055] | hayır |
| multilingual-e5-large/dense [A_text] | 0.754 | [0.663, 0.841] | -0.054 | [-0.149, +0.038] | hayır |
| mursit-large-tr-retrieval/dense+tani [A_text] | 0.748 | [0.653, 0.838] | -0.061 | [-0.161, +0.037] | hayır |
| mursit-large-tr-retrieval/dense [B_embed_text] | 0.733 | [0.636, 0.821] | -0.076 | [-0.179, +0.023] | hayır |
| bge-m3/dense [A_text] | 0.733 | [0.639, 0.822] | -0.076 | [-0.160, +0.005] | hayır |
| qwen3-embedding-0.6b/dense+tani [B_embed_text] | 0.730 | [0.634, 0.824] | -0.079 | [-0.175, +0.015] | hayır |
| qwen3-embedding-0.6b/dense [B_embed_text] | 0.722 | [0.624, 0.821] | -0.086 | [-0.187, +0.010] | hayır |
| bge-m3/sparse+tani [B_embed_text] | 0.707 | [0.615, 0.797] | -0.102 | [-0.199, -0.007] | evet, daha kötü |
| bge-m3/sparse [B_embed_text] | 0.703 | [0.610, 0.795] | -0.105 | [-0.203, -0.010] | evet, daha kötü |
| mursit-large-tr-retrieval/dense [A_text] | 0.688 | [0.587, 0.786] | -0.120 | [-0.224, -0.019] | evet, daha kötü |
| qwen3-embedding-0.6b/dense+tani [A_text] | 0.677 | [0.572, 0.777] | -0.132 | [-0.231, -0.034] | evet, daha kötü |
| qwen3-embedding-0.6b/dense [A_text] | 0.627 | [0.525, 0.729] | -0.181 | [-0.285, -0.077] | evet, daha kötü |
| bge-m3/sparse+tani [A_text] | 0.596 | [0.504, 0.692] | -0.212 | [-0.306, -0.113] | evet, daha kötü |
| bge-m3/sparse [A_text] | 0.564 | [0.463, 0.667] | -0.244 | [-0.346, -0.137] | evet, daha kötü |

## ndcg@10  (n=58 soru, referans: bge-m3/dense [B_embed_text], yüksek iyi)

| yapılandırma | ortalama | %95 aralık | referansa fark | fark %95 aralık | anlamlı mı |
|:--|--:|:--:|--:|:--:|:--:|
| bge-m3/hybrid+tani [B_embed_text] | 0.872 | [0.816, 0.924] | +0.038 | [+0.012, +0.066] | evet, daha iyi |
| bge-m3/hybrid [B_embed_text] | 0.865 | [0.809, 0.918] | +0.031 | [+0.006, +0.058] | evet, daha iyi |
| multilingual-e5-large/dense+tani [B_embed_text] | 0.857 | [0.798, 0.912] | +0.023 | [-0.025, +0.071] | hayır |
| multilingual-e5-large/dense [B_embed_text] | 0.853 | [0.793, 0.908] | +0.019 | [-0.030, +0.067] | hayır |
| bge-m3/dense+tani [B_embed_text] | 0.849 | [0.789, 0.904] | +0.014 | [+0.003, +0.031] | evet, daha iyi |
| bge-m3/hybrid+tani [A_text] | 0.837 | [0.763, 0.905] | +0.003 | [-0.063, +0.065] | hayır |
| bge-m3/dense [B_embed_text] | 0.835 | [0.774, 0.891] | - | - | (referans) |
| bge-m3/dense+tani [A_text] | 0.825 | [0.751, 0.893] | -0.010 | [-0.071, +0.050] | hayır |
| mursit-large-tr-retrieval/dense+tani [B_embed_text] | 0.811 | [0.733, 0.882] | -0.023 | [-0.109, +0.058] | hayır |
| multilingual-e5-large/dense+tani [A_text] | 0.811 | [0.739, 0.878] | -0.024 | [-0.093, +0.041] | hayır |
| bge-m3/hybrid [A_text] | 0.794 | [0.713, 0.870] | -0.041 | [-0.117, +0.032] | hayır |
| multilingual-e5-large/dense [A_text] | 0.788 | [0.713, 0.857] | -0.047 | [-0.118, +0.022] | hayır |
| mursit-large-tr-retrieval/dense+tani [A_text] | 0.775 | [0.692, 0.853] | -0.059 | [-0.145, +0.023] | hayır |
| mursit-large-tr-retrieval/dense [B_embed_text] | 0.765 | [0.680, 0.841] | -0.069 | [-0.161, +0.014] | hayır |
| bge-m3/dense [A_text] | 0.764 | [0.685, 0.841] | -0.070 | [-0.139, -0.004] | evet, daha kötü |
| qwen3-embedding-0.6b/dense+tani [B_embed_text] | 0.758 | [0.678, 0.832] | -0.077 | [-0.153, -0.005] | evet, daha kötü |
| bge-m3/sparse+tani [B_embed_text] | 0.754 | [0.683, 0.826] | -0.080 | [-0.154, -0.009] | evet, daha kötü |
| bge-m3/sparse [B_embed_text] | 0.748 | [0.674, 0.822] | -0.086 | [-0.162, -0.015] | evet, daha kötü |
| qwen3-embedding-0.6b/dense [B_embed_text] | 0.741 | [0.654, 0.822] | -0.093 | [-0.177, -0.014] | evet, daha kötü |
| mursit-large-tr-retrieval/dense [A_text] | 0.715 | [0.625, 0.800] | -0.120 | [-0.212, -0.031] | evet, daha kötü |
| qwen3-embedding-0.6b/dense+tani [A_text] | 0.707 | [0.618, 0.790] | -0.127 | [-0.207, -0.048] | evet, daha kötü |
| bge-m3/sparse+tani [A_text] | 0.673 | [0.600, 0.748] | -0.162 | [-0.231, -0.089] | evet, daha kötü |
| qwen3-embedding-0.6b/dense [A_text] | 0.654 | [0.564, 0.744] | -0.180 | [-0.267, -0.095] | evet, daha kötü |
| bge-m3/sparse [A_text] | 0.620 | [0.533, 0.708] | -0.215 | [-0.298, -0.127] | evet, daha kötü |

## unrelated_drug_top1  (n=58 soru, referans: bge-m3/dense [B_embed_text], düşük iyi)

| yapılandırma | ortalama | %95 aralık | referansa fark | fark %95 aralık | anlamlı mı |
|:--|--:|:--:|--:|:--:|:--:|
| bge-m3/dense+tani [B_embed_text] | 0.000 | [0.000, 0.000] | -0.017 | [-0.052, +0.000] | hayır |
| bge-m3/dense+tani [A_text] | 0.000 | [0.000, 0.000] | -0.017 | [-0.052, +0.000] | hayır |
| bge-m3/hybrid [B_embed_text] | 0.000 | [0.000, 0.000] | -0.017 | [-0.052, +0.000] | hayır |
| bge-m3/hybrid [A_text] | 0.000 | [0.000, 0.000] | -0.017 | [-0.052, +0.000] | hayır |
| bge-m3/hybrid+tani [A_text] | 0.000 | [0.000, 0.000] | -0.017 | [-0.052, +0.000] | hayır |
| bge-m3/hybrid+tani [B_embed_text] | 0.000 | [0.000, 0.000] | -0.017 | [-0.052, +0.000] | hayır |
| bge-m3/sparse+tani [A_text] | 0.000 | [0.000, 0.000] | -0.017 | [-0.052, +0.000] | hayır |
| bge-m3/sparse+tani [B_embed_text] | 0.000 | [0.000, 0.000] | -0.017 | [-0.052, +0.000] | hayır |
| multilingual-e5-large/dense+tani [A_text] | 0.000 | [0.000, 0.000] | -0.017 | [-0.052, +0.000] | hayır |
| multilingual-e5-large/dense+tani [B_embed_text] | 0.000 | [0.000, 0.000] | -0.017 | [-0.052, +0.000] | hayır |
| multilingual-e5-large/dense [B_embed_text] | 0.000 | [0.000, 0.000] | -0.017 | [-0.052, +0.000] | hayır |
| multilingual-e5-large/dense [A_text] | 0.000 | [0.000, 0.000] | -0.017 | [-0.052, +0.000] | hayır |
| qwen3-embedding-0.6b/dense [B_embed_text] | 0.000 | [0.000, 0.000] | -0.017 | [-0.052, +0.000] | hayır |
| qwen3-embedding-0.6b/dense+tani [A_text] | 0.000 | [0.000, 0.000] | -0.017 | [-0.052, +0.000] | hayır |
| mursit-large-tr-retrieval/dense+tani [A_text] | 0.000 | [0.000, 0.000] | -0.017 | [-0.052, +0.000] | hayır |
| mursit-large-tr-retrieval/dense+tani [B_embed_text] | 0.000 | [0.000, 0.000] | -0.017 | [-0.052, +0.000] | hayır |
| qwen3-embedding-0.6b/dense+tani [B_embed_text] | 0.000 | [0.000, 0.000] | -0.017 | [-0.052, +0.000] | hayır |
| bge-m3/sparse [A_text] | 0.017 | [0.000, 0.052] | +0.000 | [-0.052, +0.052] | hayır |
| bge-m3/dense [A_text] | 0.017 | [0.000, 0.052] | +0.000 | [+0.000, +0.000] | hayır |
| bge-m3/dense [B_embed_text] | 0.017 | [0.000, 0.052] | - | - | (referans) |
| bge-m3/sparse [B_embed_text] | 0.017 | [0.000, 0.052] | +0.000 | [-0.052, +0.052] | hayır |
| qwen3-embedding-0.6b/dense [A_text] | 0.017 | [0.000, 0.052] | +0.000 | [+0.000, +0.000] | hayır |
| mursit-large-tr-retrieval/dense [A_text] | 0.034 | [0.000, 0.086] | +0.017 | [+0.000, +0.052] | hayır |
| mursit-large-tr-retrieval/dense [B_embed_text] | 0.034 | [0.000, 0.086] | +0.017 | [+0.000, +0.052] | hayır |
