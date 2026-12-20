"""Fig. 1 (participant flow), Fig. 2 (trend) and the two-panel Fig. 3 (PR and ROC curves) of the manuscript.
Run after script 01 has finished:  python scripts/05_make_manuscript_figures.py path/to/output_primary
Requires: pandas, matplotlib, pillow.  The flow-chart counts are typed in below; they come from
participant_flow_counts.csv, train_test_counts.csv and stillbirth_identification_check.csv."""
import sys, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
U = (sys.argv[1] if len(sys.argv) > 1 else 'outputs/primary_11predictors').rstrip('/') + '/'

# ---- Fig. 2: trend
t = pd.read_csv(U + 'table2_trend_by_survey.csv'); c = pd.read_csv(U + 'table2b_components_by_survey.csv')
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), dpi=200); x = range(5)
ax[0].errorbar(x, t.weighted_pct, yerr=[t.weighted_pct - t.weighted_lo, t.weighted_hi - t.weighted_pct], fmt='o-', color='#1f4e79', capsize=3)
ax[0].set_xticks(list(x)); ax[0].set_xticklabels(t.survey); ax[0].set_ylabel('Perinatal mortality (%), survey-weighted'); ax[0].set_ylim(3, 6.6); ax[0].set_title('A. Overall', loc='left', fontsize=10)
for comp, col, lab in [('stillbirth', '#c0392b', 'Stillbirth'), ('early neonatal death', '#2e7d32', 'Early neonatal death')]:
    d = c[c.component == comp]; sh = 0.05 if comp == 'stillbirth' else -0.05
    ax[1].errorbar([i + sh for i in x], d.per1000_weighted, yerr=[d.per1000_weighted - d.lo, d.hi - d.per1000_weighted], fmt='o-', color=col, capsize=3, label=lab)
ax[1].set_xticks(list(x)); ax[1].set_xticklabels(t.survey); ax[1].set_ylabel('Rate per 1,000 pregnancies, survey-weighted'); ax[1].set_ylim(10, 38); ax[1].legend(frameon=False); ax[1].set_title('B. Components', loc='left', fontsize=10)
for a in ax: a.spines[['top', 'right']].set_visible(False); a.set_xlabel('BDHS round')
plt.tight_layout(); plt.savefig('fig_trend.png'); plt.close()

# ---- Fig. 1: flow
fig, ax = plt.subplots(figsize=(8, 7.2), dpi=200); ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
def box(x, y, w, h, txt, fc='#eaf1f8'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05', fc=fc, ec='#1f4e79', lw=1.2)); ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=8.5)
def arr(x1, y1, x2, y2): ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', color='#1f4e79'))
box(1.5, 8.6, 7, 1.1, 'Pregnancy records of 7+ months (28+ weeks) duration, five BDHS rounds\n2007: 6,317 | 2011: 8,986 | 2014: 8,069 | 2017-18: 8,902 | 2022: 8,886\nN = 41,160 records from 34,703 mothers'); arr(5, 8.6, 5, 7.8)
box(1.5, 6.6, 7, 1.1, 'Outcome available for all records (0 excluded for missing outcome)\nPerinatal deaths: 1,956 (4.75%)\nStillbirths: 993 | Early neonatal deaths: 963'); arr(5, 6.6, 5, 5.8)
box(1.5, 4.6, 7, 1.1, 'Mother-level stratified split (no mother in both sets), seed 123\nPrimary analysis: 11 predictors, 5 models'); arr(3.2, 4.6, 2.3, 3.7); arr(6.8, 4.6, 7.7, 3.7)
box(0.3, 2.5, 4.2, 1.2, 'Training set\nn = 32,923; deaths = 1,565 (4.75%)\n5-fold grouped CV: tuning, out-of-fold\nthresholds', fc='#eef7ee')
box(5.5, 2.5, 4.2, 1.2, 'Held-out test set (used once)\nn = 8,237; deaths = 391 (4.75%)\nAll reported performance metrics', fc='#fdf3e7')
box(0.3, 0.4, 4.2, 1.3, 'Live-birth sub-cohort (post hoc)\nn = 40,167; early neonatal deaths = 963\n(993 stillbirths excluded: no birth-history\nrecord)', fc='#f3eef8')
box(5.5, 0.4, 4.2, 1.3, 'Leave-one-survey-out validation\nTrain on four rounds, test on the fifth\n(5 folds; 200 bootstrap resamples)', fc='#f3eef8')
plt.savefig('fig_flow.png', bbox_inches='tight'); plt.close()

# ---- Fig. 3: PR (A) and ROC (B) side by side
a = Image.open(U + 'fig2A_PR_curves.png').convert('RGB'); b = Image.open(U + 'fig2B_ROC_curves.png').convert('RGB')
h = min(a.height, b.height); a = a.resize((int(a.width * h / a.height), h)); b = b.resize((int(b.width * h / b.height), h))
im = Image.new('RGB', (a.width + b.width, h), 'white'); im.paste(a, (0, 0)); im.paste(b, (a.width, 0)); im.save('fig_discrim.png')
print('wrote fig_trend.png, fig_flow.png, fig_discrim.png')
