#!/usr/bin/env python3
# ============================================================
# PRAKTIKUM ANALISIS DAN VISUALISASI DATA E-COMMERCE
# Analisis Performa Penjualan E-commerce
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import datetime as dt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from scipy import stats

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 70)
print("ANALISIS PERFORMA PENJUALAN E-COMMERCE".center(70))
print("=" * 70)

# ============================================================
# 1. LOAD DATA
# ============================================================
print("\n[1] LOAD DATA")
df = pd.read_csv("data_praktikum_analisis.csv")
print(f"✓ Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# ============================================================
# 2. DATA CLEANING & PREPROCESSING
# ============================================================
print("\n[2] DATA CLEANING")
df["Total_Sales"] = df["Total_Sales"].fillna(df["Quantity"] * df["Price_Per_Unit"])
df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
df = df.dropna(subset=["Total_Sales", "Quantity", "Order_Date"])
df = df[(df["Total_Sales"] > 0) & (df["Quantity"] > 0)]
df["Price_Per_Unit"] = df["Total_Sales"] / df["Quantity"]
df["Month"] = df["Order_Date"].dt.to_period("M").astype(str)
print(f"✓ Data cleaned: {df.shape[0]} rows remaining")

# ============================================================
# 3. VISUALISASI 1: TREN PENJUALAN BULANAN (Line Chart)
# ============================================================
print("\n[3] VISUALISASI 1 - TREN PENJUALAN BULANAN")
monthly = df.groupby("Month")["Total_Sales"].sum().reset_index().sort_values("Month")

fig, ax = plt.subplots(figsize=(14, 7))
ax.plot(range(len(monthly)), monthly["Total_Sales"].values, 
        marker="o", linewidth=3, markersize=10, color="#2E86AB", 
        markerfacecolor="#A23B72", markeredgewidth=2)
ax.fill_between(range(len(monthly)), monthly["Total_Sales"].values, alpha=0.2, color="#2E86AB")
ax.set_xlabel("Bulan", fontsize=12, fontweight='bold')
ax.set_ylabel("Total Penjualan (Rp)", fontsize=12, fontweight='bold')
ax.set_title("TREN PENJUALAN BULANAN 2023", fontsize=15, fontweight='bold', pad=20)
ax.set_xticks(range(len(monthly)))
ax.set_xticklabels(monthly["Month"].values, rotation=45, ha='right')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'Rp {x/1e9:.1f}M'))
ax.grid(True, alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig("01_tren.png", dpi=300, bbox_inches='tight')
plt.close()
print("✓ 01_tren.png saved")

# ============================================================
# 4. VISUALISASI 2: HEATMAP KORELASI
# ============================================================
print("\n[4] VISUALISASI 2 - HEATMAP KORELASI")
correlation = df[["Total_Sales", "Quantity", "Price_Per_Unit", "Ad_Budget"]].corr()

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(correlation, annot=True, cmap="RdYlGn", center=0, square=True, 
            linewidths=2.5, fmt='.3f', annot_kws={"size": 11, "weight": "bold"}, ax=ax)
ax.set_title("HEATMAP KORELASI ANTAR VARIABEL", fontsize=15, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig("02_korelasi.png", dpi=300, bbox_inches='tight')
plt.close()
print("✓ 02_korelasi.png saved")

# ============================================================
# 5. TUGAS 1: IDENTIFIKASI PRODUK UNDERPERFORMER (Scatter Plot)
# ============================================================
print("\n[5] TUGAS 1 - IDENTIFIKASI PRODUK UNDERPERFORMER")
prod = df.groupby("Product_Category").agg(
    Total_Qty=("Quantity", "sum"),
    Avg_Price=("Price_Per_Unit", "mean"),
    Total_Sales=("Total_Sales", "sum"),
    Count=("Order_ID", "count")
).reset_index()

avg_price_threshold = prod["Avg_Price"].mean()
low_qty_threshold = prod["Total_Qty"].quantile(0.25)
underperformers = prod[(prod["Avg_Price"] > avg_price_threshold) & 
                       (prod["Total_Qty"] < low_qty_threshold)]

print(f"\n  📊 THRESHOLD:")
print(f"     • Rata-rata Harga: Rp {avg_price_threshold:,.0f}")
print(f"     • Kuantitas Rendah (Q1): {low_qty_threshold:,.0f}")
print(f"\n  ⚠️  PRODUK UNDERPERFORMER:")
if len(underperformers) > 0:
    for _, row in underperformers.iterrows():
        print(f"     • {row['Product_Category']}: Harga Rp {row['Avg_Price']:,.0f}, Qty {row['Total_Qty']:,.0f}")
else:
    print(f"     • Tidak ada produk underperformer")

fig, ax = plt.subplots(figsize=(12, 8))
colors = ['#E63946' if cat in underperformers["Product_Category"].values else '#06A77D' 
          for cat in prod["Product_Category"]]
ax.scatter(prod["Avg_Price"], prod["Total_Qty"], s=prod["Count"]*60, c=colors, 
           alpha=0.65, edgecolors='black', linewidth=2)
ax.axvline(avg_price_threshold, linestyle="--", color='#F77F00', linewidth=2.5, 
           label=f'Avg Price')
ax.axhline(low_qty_threshold, linestyle="--", color='#FFB703', linewidth=2.5, 
           label=f'Q1 Qty')

for _, row in prod.iterrows():
    ax.annotate(row["Product_Category"], (row["Avg_Price"], row["Total_Qty"]),
               fontsize=9, ha='center', fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.2))

ax.set_xlabel("Rata-rata Harga per Unit (Rp)", fontsize=12, fontweight='bold')
ax.set_ylabel("Total Kuantitas Terjual", fontsize=12, fontweight='bold')
ax.set_title("TUGAS 1: ANALISIS UNDERPERFORMER", fontsize=15, fontweight='bold', pad=20)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("03_underperformer.png", dpi=300, bbox_inches='tight')
plt.close()
print("✓ 03_underperformer.png saved")

# ============================================================
# 6. TUGAS 2: RFM ANALYSIS (Segmentasi Pelanggan)
# ============================================================
print("\n[6] TUGAS 2 - SEGMENTASI PELANGGAN (RFM ANALYSIS)")

snapshot_date = df["Order_Date"].max() + dt.timedelta(days=1)

rfm = df.groupby("CustomerID").agg(
    Recency=("Order_Date", lambda x: (snapshot_date - x.max()).days),
    Frequency=("Order_ID", "count"),
    Monetary=("Total_Sales", "sum")
).reset_index()

rfm["R_Score"] = pd.qcut(rfm["Recency"], 5, labels=[5,4,3,2,1], duplicates='drop').astype(int)
rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5, 
                         labels=[1,2,3,4,5], duplicates='drop').astype(int)
rfm["M_Score"] = pd.qcut(rfm["Monetary"], 5, labels=[1,2,3,4,5], duplicates='drop').astype(int)
rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]

def segment_rfm(score):
    if score >= 13:
        return "Champions"
    elif score >= 10:
        return "Loyal Customers"
    elif score >= 7:
        return "Potential Loyalists"
    elif score >= 5:
        return "At Risk"
    else:
        return "Lost"

rfm["Segment"] = rfm["RFM_Score"].apply(segment_rfm)

print(f"\n  📊 TOTAL PELANGGAN: {len(rfm)}")
print(f"\n  📋 DISTRIBUSI SEGMEN:")
for segment_name in ["Champions", "Loyal Customers", "Potential Loyalists", "At Risk", "Lost"]:
    count = len(rfm[rfm["Segment"] == segment_name])
    if count > 0:
        pct = count / len(rfm) * 100
        print(f"     • {segment_name}: {count} ({pct:.1f}%)")

print(f"\n  ⭐ TOP 5 PELANGGAN (Champions):")
top_customers = rfm[rfm["Segment"] == "Champions"].nlargest(5, "RFM_Score")
if len(top_customers) > 0:
    for _, row in top_customers.iterrows():
        print(f"     • Cust {int(row['CustomerID'])}: Recency={row['Recency']}d, Freq={row['Frequency']}, Monetary=Rp {row['Monetary']:,.0f}")

fig, ax = plt.subplots(figsize=(12, 7))
seg_counts = rfm["Segment"].value_counts()
colors_seg = ["#06A77D", "#FFB703", "#F77F00", "#E63946", "#8B0000"]
ax.barh(seg_counts.index, seg_counts.values, color=colors_seg, edgecolor='black', linewidth=2)
for i, (idx, val) in enumerate(zip(seg_counts.index, seg_counts.values)):
    pct = val / len(rfm) * 100
    ax.text(val, i, f' {val} ({pct:.1f}%)', va='center', fontweight='bold', fontsize=10)
ax.set_xlabel("Jumlah Pelanggan", fontsize=12, fontweight='bold')
ax.set_title("TUGAS 2: DISTRIBUSI SEGMEN RFM", fontsize=15, fontweight='bold', pad=20)
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig("05_rfm_segment.png", dpi=300, bbox_inches='tight')
plt.close()
print("✓ 05_rfm_segment.png saved")

# ============================================================
# 7. TUGAS 3: EFISIENSI KATEGORI PRODUK
# ============================================================
print("\n[7] TUGAS 3 - ANALISIS EFISIENSI KATEGORI PRODUK")

cat = df.groupby("Product_Category").agg(
    Revenue=("Total_Sales", "sum"),
    Ad_Budget=("Ad_Budget", "sum"),
    Quantity=("Quantity", "sum")
).reset_index()

cat["Efficiency"] = cat["Revenue"] / cat["Ad_Budget"]
cat["ROI"] = ((cat["Revenue"] - cat["Ad_Budget"]) / cat["Ad_Budget"] * 100)
cat = cat.sort_values("Efficiency", ascending=True)

print(f"\n  📊 EFISIENSI KATEGORI (Diurutkan dari Tidak Efisien ke Efisien):")
for _, row in cat.iterrows():
    print(f"     • {row['Product_Category']}: Rp {row['Efficiency']:.2f}/Rp (ROI: {row['ROI']:+.1f}%)")

fig, ax = plt.subplots(figsize=(12, 7))
colors_eff = ['#E63946' if x < cat["Efficiency"].median() else '#06A77D' 
              for x in cat["Efficiency"]]
ax.barh(cat["Product_Category"], cat["Efficiency"], color=colors_eff, edgecolor='black', linewidth=2)
for i, (idx, eff, roi) in enumerate(zip(cat.index, cat["Efficiency"], cat["ROI"])):
    ax.text(eff, i, f' Rp {eff:.2f} (ROI: {roi:+.1f}%)', va='center', fontweight='bold', fontsize=10)
ax.set_xlabel("Efisiensi (Revenue / Ad Budget)", fontsize=12, fontweight='bold')
ax.set_ylabel("Kategori Produk", fontsize=12, fontweight='bold')
ax.set_title("TUGAS 3: EFISIENSI ALOKASI BUDGET IKLAN", fontsize=15, fontweight='bold', pad=20)
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig("04_efisiensi.png", dpi=300, bbox_inches='tight')
plt.close()
print("✓ 04_efisiensi.png saved")

# ============================================================
# 8. TUGAS 4: UJI HIPOTESIS (T-Test)
# ============================================================
print("\n[8] TUGAS 4 - UJI HIPOTESIS STATISTIK")

median_ads = df["Ad_Budget"].median()
high_ads = df[df["Ad_Budget"] > median_ads]["Total_Sales"]
low_ads = df[df["Ad_Budget"] <= median_ads]["Total_Sales"]

t_stat, p_value = stats.ttest_ind(high_ads, low_ads)

print(f"\n  ❓ PERTANYAAN:")
print(f"     Apakah peningkatan Ad_Budget menghasilkan peningkatan Sales SIGNIFIKAN?")
print(f"\n  📊 STATISTIK DESKRIPTIF:")
print(f"     • Median Ad_Budget: Rp {median_ads:,.0f}")
print(f"     • Mean Sales (Ad_Budget > Median): Rp {high_ads.mean():,.0f}")
print(f"     • Mean Sales (Ad_Budget ≤ Median): Rp {low_ads.mean():,.0f}")
print(f"     • Selisih: Rp {high_ads.mean() - low_ads.mean():,.0f}")
print(f"\n  📈 HASIL T-TEST:")
print(f"     • t-statistic: {t_stat:.4f}")
print(f"     • p-value: {p_value:.6f}")

if p_value < 0.05:
    print(f"\n  ✅ SIGNIFIKAN (p < 0.05): Ad_Budget memiliki pengaruh SIGNIFIKAN pada Sales")
else:
    print(f"\n  ❌ TIDAK SIGNIFIKAN (p ≥ 0.05): Ad_Budget TIDAK signifikan mempengaruhi Sales")

fig, ax = plt.subplots(figsize=(12, 7))
bp = ax.boxplot([low_ads, high_ads], labels=['Iklan Rendah\n(≤ Median)', 'Iklan Tinggi\n(> Median)'],
                patch_artist=True, widths=0.6)

for patch, col in zip(bp['boxes'], ['#FFB703', '#06A77D']):
    patch.set_facecolor(col)
    patch.set_alpha(0.7)

for elem in ['whiskers', 'fliers', 'means', 'medians', 'caps']:
    plt.setp(bp[elem], color='black', linewidth=2)

ax.set_ylabel("Total Penjualan (Rp)", fontsize=12, fontweight='bold')
ax.set_title(f"TUGAS 4: UJI HIPOTESIS (p-value = {p_value:.4f})", fontsize=15, fontweight='bold', pad=20)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("06_hypothesis_test.png", dpi=300, bbox_inches='tight')
plt.close()
print("✓ 06_hypothesis_test.png saved")

# ============================================================
# 9. REGRESI LINEAR SEDERHANA
# ============================================================
print("\n[9] REGRESI LINEAR SEDERHANA - PREDIKSI")

X = df[["Ad_Budget"]].values
y = df["Total_Sales"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

r2_train = model.score(X_train, y_train)
r2_test = model.score(X_test, y_test)
coef = model.coef_[0]
intercept = model.intercept_

print(f"\n  🤖 HASIL MODEL REGRESI LINEAR:")
print(f"     • Persamaan: Total_Sales = {coef:.6f} × Ad_Budget + {intercept:,.0f}")
print(f"     • Koefisien: {coef:.6f}")
print(f"     • Intercept: Rp {intercept:,.0f}")
print(f"     • R² Score (Train): {r2_train:.4f}")
print(f"     • R² Score (Test): {r2_test:.4f}")
print(f"\n  💡 Interpretasi: Setiap Rp 1.000.000 Ad_Budget → Rp {coef*1e6:,.0f} Sales")

fig, ax = plt.subplots(figsize=(12, 7))
ax.scatter(X_test, y_test, alpha=0.6, s=80, color='#2E86AB', edgecolors='black', linewidth=1, label='Data Test')
y_pred = model.predict(X_test)
ax.plot(X_test, y_pred, color='#E63946', linewidth=3, label='Garis Regresi')

ax.set_xlabel("Ad Budget (Rp)", fontsize=12, fontweight='bold')
ax.set_ylabel("Total Sales (Rp)", fontsize=12, fontweight='bold')
ax.set_title(f"REGRESI LINEAR: Ad Budget vs Total Sales (R² = {r2_test:.4f})", fontsize=15, fontweight='bold', pad=20)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'Rp {x/1e6:.0f}M'))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'Rp {x/1e6:.0f}M'))
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("07_regression.png", dpi=300, bbox_inches='tight')
plt.close()
print("✓ 07_regression.png saved")

# ============================================================
# 10. SUMMARY & RECOMMENDATIONS
# ============================================================
print("\n" + "=" * 70)
print("KESIMPULAN DAN REKOMENDASI".center(70))
print("=" * 70)

best_category = cat.iloc[-1]["Product_Category"]
worst_category = cat.iloc[0]["Product_Category"]
champions_count = len(rfm[rfm["Segment"] == "Champions"])
champions_value = rfm[rfm["Segment"] == "Champions"]["Monetary"].sum()

print(f"\n📌 KEY FINDINGS:")

print(f"\n   1. PRODUK UNDERPERFORMER:")
if len(underperformers) > 0:
    for _, row in underperformers.iterrows():
        print(f"      • {row['Product_Category']}")
else:
    print(f"      • Tidak ada produk underperformer")

print(f"\n   2. KATEGORI TERBAIK: {best_category}")
print(f"      • Efisiensi: Rp {cat.iloc[-1]['Efficiency']:.2f}/Rp")
print(f"      • ROI: {cat.iloc[-1]['ROI']:+.1f}%")

print(f"\n   3. KATEGORI TERBURUK: {worst_category}")
print(f"      • Efisiensi: Rp {cat.iloc[0]['Efficiency']:.2f}/Rp")
print(f"      • ROI: {cat.iloc[0]['ROI']:+.1f}%")

print(f"\n   4. PENGARUH IKLAN: {'SIGNIFIKAN ✅' if p_value < 0.05 else 'TIDAK SIGNIFIKAN ❌'} (p={p_value:.6f})")

print(f"\n   5. CUSTOMER VALUE: {champions_count} Champions (Rp {champions_value:,.0f})")

print(f"\n💡 REKOMENDASI STRATEGIS:")
print(f"   ✓ Fokus investasi pada {best_category}")
print(f"   ✓ Audit dan perbaiki {worst_category}")
print(f"   ✓ Program loyalitas untuk {champions_count} Champions")
print(f"   ✓ Gunakan model regresi untuk prediksi ROI")

print("\n" + "=" * 70)
print("✓ ANALISIS SELESAI".center(70))
print("=" * 70 + "\n")
