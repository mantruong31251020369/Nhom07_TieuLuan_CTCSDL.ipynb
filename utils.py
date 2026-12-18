import requests
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.cluster import KMeans

# hàm lay_thoi_tiet
def lay_thoi_tiet (lat, lon, tu_ngay, den_ngay):
    """Lấy thời tiết theo ngày từ Open-Meteo. (Ngọc Mẫn)"""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": tu_ngay,
        "end_date": den_ngay,
        "daily":"temperature_2m_max,temperature_2m_min,"
        "precipitation_sum,wind_speed_10m_max",
        "timezone": "Asia/Riyadh"
    }
    try:
        r = requests.get(url, params=params)
        if r.status_code == 200:
            df = pd.DataFrame(r.json()["daily"])
            df.columns = ["ngay", "nhiet_do_max", "nhiet_do_min", "luong_mua", "gio_max"]
            return df
        print ("Lỗi:", r.status_code)
    except Exception as e:
        print ("Lỗi:", e)
    return pd.DataFrame()

# hàm ghi_nhat_ky
def ghi_nhat_ky (nhat_ky, thao_tac, ly_do, truoc, sau):
    """Thêm 1 dòng vào nhật ký làm sạch dữ liệu. (Ngọc Mẫn)"""
    nhat_ky.append({
    "Bước": len (nhat_ky) + 1,
    "Thao tác": thao_tac,
    "Lý do": ly_do,
    "Trước": truoc,
    "Sau": sau
})
    return nhat_ky

# hàm ve_cot
def ve_cot(df, x_col, y_col, title, xlabel, ylabel, color="royalblue"):
    """Vẽ biểu đồ cột có tiêu đề và nhãn trục, trả về hình vẽ. (Tú Anh)"""
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=df, x=x_col, y=y_col, color=color, ax=ax)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    return fig

# hàm luu_bieu_do
def luu_bieu_do(fig, filename):
    """Lưu biểu đồ vào thư mục images/ với độ phân giải 300 dpi. (Tú Anh)"""
    os.makedirs("images", exist_ok=True)
    filepath = os.path.join("images", filename)
    fig.savefig(filepath, dpi=300, bbox_inches="tight")
    print("Đã lưu biểu đồ:", filepath)

#hàm danh_gia_mo_hinh
def danh_gia_mo_hinh(model, X_te, y_te, ten=""):
    """Tính MAE, RMSE, R² của mô hình hồi quy trên tập kiểm tra. (Bảo Vân)"""
    p = model.predict(X_te)
    return {"Mô hình": ten,
            "MAE": round(mean_absolute_error(y_te, p), 2),
            "RMSE": round(mean_squared_error(y_te, p) ** 0.5, 2),
            "R²": round(r2_score(y_te, p), 3)}

#hàm chon_so_cum
def chon_so_cum(Z, ks=range(2, 9)):
    """Chạy K-Means với từng k, vẽ Elbow và Silhouette để chọn số cụm. (Bảo Vân)"""
    inertia, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(Z, km.labels_))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(ks, inertia, marker="o"); ax[0].set(title="Elbow", xlabel="k", ylabel="Inertia")
    ax[1].plot(ks, sil, marker="o", color="#2da44e"); ax[1].set(title="Silhouette", xlabel="k")
    bang = pd.DataFrame({"k": list(ks), "Inertia": inertia, "Silhouette": sil}).round(3)
    return bang, fig
