# ============================================================
# IMPORT LIBRARY
# ============================================================
import cv2                         # OpenCV: membaca, menulis, dan memproses gambar
import numpy as np                 # NumPy: operasi array dan perhitungan numerik
import matplotlib.pyplot as plt    # Matplotlib: membuat grafik dan menampilkan gambar
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # Jembatan antara matplotlib dan Tkinter agar grafik tampil di dalam window GUI
from tkinter import *              # Tkinter: seluruh komponen dasar GUI (Frame, Label, Button, dll.)
from tkinter import filedialog, simpledialog, messagebox, ttk
# filedialog   → dialog buka/simpan file
# simpledialog → dialog input angka/teks dari user
# messagebox   → dialog pesan error / info / warning
# ttk          → widget Tkinter bertema modern (dipakai untuk Separator)

# ============================================================
# VARIABEL GLOBAL
# ============================================================
gambar      = None   # Menyimpan gambar utama yang di-load user (array BGR dari OpenCV)
gambar_ref  = None   # Menyimpan gambar referensi untuk fitur Histogram Matching
gray        = None   # Menyimpan versi grayscale dari gambar utama

canvas_widget = None  # Menyimpan objek FigureCanvasTkAgg yang sedang ditampilkan di GUI
current_fig   = None  # Menyimpan objek Figure matplotlib yang sedang aktif


# ============================================================
# FUNGSI BANTUAN: CEK GAMBAR
# ============================================================
def cek_gambar():
    """
    Memastikan gambar sudah di-load sebelum operasi dijalankan.
    Menampilkan pesan error jika gambar belum tersedia.
    Mengembalikan True jika gambar ada, False jika belum.
    """
    if gambar is None:
        messagebox.showerror("Error", "Load gambar dulu!")
        return False
    return True


# ============================================================
# FUNGSI TAMPIL: EMBED MATPLOTLIB KE DALAM TKINTER
# ============================================================
def tampil_figure(fig):
    """
    Menampilkan figure matplotlib langsung di dalam area GUI (frame_canvas),
    bukan membuka jendela matplotlib baru.
    Jika sudah ada canvas sebelumnya, canvas lama dihapus dulu.
    """
    global canvas_widget, current_fig

    # Jika ada canvas matplotlib lama yang masih tampil, hancurkan widget-nya
    # agar tidak bertumpuk dengan canvas baru
    if canvas_widget is not None:
        canvas_widget.get_tk_widget().destroy()

    current_fig = fig  # Simpan referensi figure yang aktif

    # FigureCanvasTkAgg: menghubungkan figure matplotlib dengan frame Tkinter
    # master=frame_canvas berarti figure akan ditempel di dalam frame_canvas
    canvas_widget = FigureCanvasTkAgg(fig, master=frame_canvas)
    canvas_widget.draw()  # Render/gambar figure ke canvas

    # Tampilkan widget canvas agar memenuhi area yang tersedia
    canvas_widget.get_tk_widget().pack(fill=BOTH, expand=True)

    # Perbarui teks di status bar bagian bawah GUI
    status_var.set("✔ Gambar berhasil diproses")


def tampil_semua(img_asli, img_hasil, judul):
    """
    Membuat layout 2x2 panel:
      [0,0] Gambar input asli       [0,1] Histogram gambar input
      [1,0] Gambar hasil operasi    [1,1] Histogram gambar hasil
    """
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))  # Buat grid 2 baris x 2 kolom
    fig.suptitle(judul, fontsize=13, fontweight='bold')  # Judul keseluruhan figure

    # Panel [0,0]: tampilkan gambar input (konversi BGR ke RGB karena imshow butuh RGB)
    axes[0, 0].imshow(cv2.cvtColor(img_asli, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Input")
    axes[0, 0].axis('off')  # Sembunyikan sumbu x dan y

    # Panel [0,1]: tampilkan histogram gambar input (dalam grayscale)
    axes[0, 1].plot(histogram_manual(cv2.cvtColor(img_asli, cv2.COLOR_BGR2GRAY)), color='steelblue')
    axes[0, 1].set_title("Histogram Input")
    axes[0, 1].set_xlim([0, 255])  # Sumbu x dari 0 (hitam) sampai 255 (putih)

    # Panel [1,0]: tampilkan gambar hasil
    # Cek apakah gambar hasil grayscale (2 dimensi) atau RGB (3 dimensi)
    if len(img_hasil.shape) == 2:
        axes[1, 0].imshow(img_hasil, cmap='gray')  # Grayscale: pakai colormap abu-abu
    else:
        axes[1, 0].imshow(cv2.cvtColor(img_hasil, cv2.COLOR_BGR2RGB))  # RGB: konversi dulu
    axes[1, 0].set_title("Output")
    axes[1, 0].axis('off')

    # Panel [1,1]: tampilkan histogram gambar hasil
    if len(img_hasil.shape) == 2:
        axes[1, 1].plot(histogram_manual(img_hasil), color='tomato')
    else:
        # Jika RGB, konversi ke gray dulu sebelum dihitung histogramnya
        axes[1, 1].plot(histogram_manual(cv2.cvtColor(img_hasil, cv2.COLOR_BGR2GRAY)), color='tomato')
    axes[1, 1].set_title("Histogram Output")
    axes[1, 1].set_xlim([0, 255])

    fig.tight_layout()   # Rapikan jarak antar panel agar tidak saling tumpang tindih
    tampil_figure(fig)   # Kirim figure ke GUI


# ============================================================
# LOAD GAMBAR
# ============================================================
def load_gambar():
    """
    Membuka dialog file explorer untuk memilih gambar,
    lalu membacanya dengan OpenCV dan menampilkan hasilnya.
    """
    global gambar, gray

    # Buka dialog pemilihan file; hanya menampilkan format gambar yang didukung
    path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp"), ("All Files", "*.*")]
    )
    if not path:
        return  # User menekan Cancel, tidak ada yang dilakukan

    gambar = cv2.imread(path)   # Baca gambar dari path → hasilnya array NumPy format BGR
    if gambar is None:
        messagebox.showerror("Error", "Gagal membaca gambar!")  # File rusak atau bukan gambar
        return

    # Buat versi grayscale dari gambar untuk dipakai oleh operasi-operasi lain
    gray = cv2.cvtColor(gambar, cv2.COLOR_BGR2GRAY)

    # Perbarui info bar di GUI: tampilkan nama file dan ukuran gambar (lebar x tinggi)
    label_info.config(text=f"Gambar: {path.split('/')[-1]}  |  Ukuran: {gambar.shape[1]}x{gambar.shape[0]}")

    # Tampilkan gambar dan histogramnya sebagai preview awal
    tampil_semua(gambar, gray, "Gambar Asli")


def load_referensi():
    """
    Membuka dialog file explorer untuk memilih gambar referensi.
    Gambar referensi digunakan oleh fitur Histogram Matching.
    """
    global gambar_ref

    path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.tiff"), ("All Files", "*.*")]
    )
    if not path:
        return

    gambar_ref = cv2.imread(path)  # Baca gambar referensi
    if gambar_ref is None:
        messagebox.showerror("Error", "Gagal membaca gambar referensi!")
        return

    # Tampilkan nama file referensi di info bar kanan atas
    label_ref.config(text=f"Referensi: {path.split('/')[-1]}")
    status_var.set("Gambar referensi berhasil dimuat")


# ============================================================
# HISTOGRAM MANUAL
# ============================================================
def histogram_manual(img):
    """
    Menghitung histogram gambar grayscale secara manual (tanpa fungsi bawaan).
    Histogram = frekuensi kemunculan setiap nilai intensitas pixel (0-255).

    Parameter:
        img  -> array 2D gambar grayscale
    Return:
        hist -> array berisi jumlah pixel untuk tiap nilai intensitas (panjang 256)
    """
    hist = np.zeros(256)           # Inisialisasi array 256 elemen bernilai 0

    for i in range(img.shape[0]):      # Iterasi setiap baris pixel
        for j in range(img.shape[1]):  # Iterasi setiap kolom pixel
            hist[img[i, j]] += 1       # Tambahkan hitungan sesuai nilai intensitas pixel

    return hist


def histogram_rgb():
    """
    Menampilkan histogram terpisah untuk masing-masing channel warna:
    Blue (B), Green (G), Red (R), ditampilkan dalam satu grafik yang sama.
    """
    if not cek_gambar(): return

    colors    = ('b', 'g', 'r')                      # Urutan channel di OpenCV (BGR)
    labels    = ('Blue', 'Green', 'Red')             # Label untuk legenda grafik
    color_hex = ('royalblue', 'seagreen', 'tomato')  # Warna garis tiap channel

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))   # Layout 1 baris x 2 kolom
    fig.suptitle("Histogram RGB", fontsize=13, fontweight='bold')

    # Panel kiri: tampilkan gambar asli dalam format RGB
    axes[0].imshow(cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Gambar RGB")
    axes[0].axis('off')

    # Panel kanan: plot histogram tiap channel dalam satu grafik
    for i, (col, lbl, hx) in enumerate(zip(colors, labels, color_hex)):
        hist = histogram_manual(gambar[:, :, i])  # Ambil 1 channel lalu hitung histogram
        axes[1].plot(hist, color=hx, label=lbl, alpha=0.8)  # alpha=0.8: sedikit transparan

    axes[1].legend()                           # Tampilkan keterangan warna
    axes[1].set_title("Histogram per Channel")
    axes[1].set_xlim([0, 255])

    fig.tight_layout()
    tampil_figure(fig)


# ============================================================
# OPERASI CITRA
# ============================================================

def negatif():
    """
    Membuat citra negatif: setiap pixel dibalik nilainya.
    Rumus: hasil = 255 - nilai_pixel
    Pixel terang (255) menjadi gelap (0), dan sebaliknya.
    """
    if not cek_gambar(): return
    hasil = 255 - gray          # Operasi vektor NumPy, berlaku ke seluruh pixel sekaligus
    tampil_semua(gambar, hasil, "Negatif")


def balik_negatif():
    """
    Membuat negatif lalu membaliknya kembali sehingga hasilnya sama dengan gambar asli.
    Tujuan: membuktikan bahwa operasi negatif bersifat reversibel.
    Rumus: 255 - (255 - pixel) = pixel
    """
    if not cek_gambar(): return
    hasil = 255 - (255 - gray)  # Dua kali operasi negatif, kembali ke nilai aslinya
    tampil_semua(gambar, hasil, "Balikan Negatif")


def brightness():
    """
    Menambah atau mengurangi kecerahan gambar.
    Nilai positif membuat gambar lebih terang, nilai negatif lebih gelap.
    Hasilnya di-clip ke rentang [0, 255] agar tidak overflow (nilai di luar batas).
    """
    if not cek_gambar(): return

    # Minta input nilai brightness dari user (bilangan bulat)
    val = simpledialog.askinteger("Brightness", "Masukkan nilai brightness (-255 s/d 255):")
    if val is None: return  # User tekan Cancel

    # Konversi ke int16 dulu agar penjumlahan bisa menampung nilai negatif atau lebih dari 255,
    # kemudian clip ke [0,255] dan kembalikan ke tipe uint8
    gray_hasil = np.clip(gray.astype(np.int16) + val, 0, 255).astype(np.uint8)
    rgb_hasil  = np.clip(gambar.astype(np.int16) + val, 0, 255).astype(np.uint8)

    # Layout 2 baris x 3 kolom:
    # Baris atas  : gambar input | gray hasil | rgb hasil
    # Baris bawah : histogram input | histogram gray | histogram rgb
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    fig.suptitle(f"Brightness  (val={val})", fontsize=13, fontweight='bold')

    axes[0,0].imshow(cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)); axes[0,0].set_title("Input"); axes[0,0].axis('off')
    axes[0,1].imshow(gray_hasil, cmap='gray'); axes[0,1].set_title("Gray Hasil"); axes[0,1].axis('off')
    axes[0,2].imshow(cv2.cvtColor(rgb_hasil, cv2.COLOR_BGR2RGB)); axes[0,2].set_title("RGB Hasil"); axes[0,2].axis('off')

    axes[1,0].plot(histogram_manual(gray), color='gray'); axes[1,0].set_title("Hist Input"); axes[1,0].set_xlim([0,255])
    axes[1,1].plot(histogram_manual(gray_hasil), color='steelblue'); axes[1,1].set_title("Hist Gray Hasil"); axes[1,1].set_xlim([0,255])
    axes[1,2].plot(histogram_manual(cv2.cvtColor(rgb_hasil, cv2.COLOR_BGR2GRAY)), color='tomato'); axes[1,2].set_title("Hist RGB Hasil"); axes[1,2].set_xlim([0,255])

    fig.tight_layout()
    tampil_figure(fig)


def log_transform():
    """
    Transformasi logaritmik: memperjelas detail pada area gelap (nilai intensitas rendah).
    Rumus: s = c * log(1 + r)
      r = nilai pixel asli
      c = konstanta pengali yang dimasukkan user
      s = nilai pixel hasil
    Nilai 1 ditambahkan agar log tidak bernilai tak terhingga ketika r=0.
    """
    if not cek_gambar(): return

    c = simpledialog.askfloat("Log Transform", "Masukkan nilai c:")
    if c is None: return

    # Konversi ke float32 dulu agar perhitungan log lebih akurat
    hasil     = np.clip(c * np.log(1 + gray.astype(np.float32)), 0, 255).astype(np.uint8)
    rgb_hasil = np.clip(c * np.log(1 + gambar.astype(np.float32)), 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    fig.suptitle(f"Log Transform  (c={c})", fontsize=13, fontweight='bold')

    axes[0,0].imshow(cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)); axes[0,0].set_title("Input"); axes[0,0].axis('off')
    axes[0,1].imshow(hasil, cmap='gray'); axes[0,1].set_title("Gray Hasil"); axes[0,1].axis('off')
    axes[0,2].imshow(cv2.cvtColor(rgb_hasil, cv2.COLOR_BGR2RGB)); axes[0,2].set_title("RGB Hasil"); axes[0,2].axis('off')

    axes[1,0].plot(histogram_manual(gray), color='gray'); axes[1,0].set_title("Hist Input"); axes[1,0].set_xlim([0,255])
    axes[1,1].plot(histogram_manual(hasil), color='steelblue'); axes[1,1].set_title("Hist Gray Hasil"); axes[1,1].set_xlim([0,255])
    axes[1,2].plot(histogram_manual(cv2.cvtColor(rgb_hasil, cv2.COLOR_BGR2GRAY)), color='tomato'); axes[1,2].set_title("Hist RGB Hasil"); axes[1,2].set_xlim([0,255])

    fig.tight_layout()
    tampil_figure(fig)


def gamma_transform():
    """
    Koreksi gamma (power-law transform): mengatur kecerahan secara non-linear.
    Rumus: s = (r / 255)^gamma * 255
      gamma < 1 -> gambar lebih terang (memperjelas area gelap)
      gamma > 1 -> gambar lebih gelap  (memperjelas area terang)
      gamma = 1 -> tidak ada perubahan
    """
    if not cek_gambar(): return

    gamma = simpledialog.askfloat("Gamma", "Masukkan nilai gamma:")
    if gamma is None: return

    # Normalisasi pixel ke rentang [0,1] -> pangkatkan dengan gamma -> kembalikan ke [0,255]
    hasil     = (np.power(gray / 255.0, gamma) * 255).astype(np.uint8)
    rgb_hasil = (np.power(gambar / 255.0, gamma) * 255).astype(np.uint8)

    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    fig.suptitle(f"Gamma Transform  (y={gamma})", fontsize=13, fontweight='bold')

    axes[0,0].imshow(cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)); axes[0,0].set_title("Input"); axes[0,0].axis('off')
    axes[0,1].imshow(hasil, cmap='gray'); axes[0,1].set_title("Gray Hasil"); axes[0,1].axis('off')
    axes[0,2].imshow(cv2.cvtColor(rgb_hasil, cv2.COLOR_BGR2RGB)); axes[0,2].set_title("RGB Hasil"); axes[0,2].axis('off')

    axes[1,0].plot(histogram_manual(gray), color='gray'); axes[1,0].set_title("Hist Input"); axes[1,0].set_xlim([0,255])
    axes[1,1].plot(histogram_manual(hasil), color='steelblue'); axes[1,1].set_title("Hist Gray Hasil"); axes[1,1].set_xlim([0,255])
    axes[1,2].plot(histogram_manual(cv2.cvtColor(rgb_hasil, cv2.COLOR_BGR2GRAY)), color='tomato'); axes[1,2].set_title("Hist RGB Hasil"); axes[1,2].set_xlim([0,255])

    fig.tight_layout()
    tampil_figure(fig)


def contrast_stretch():
    """
    Peregangan kontras (contrast stretching):
    Meregangkan rentang intensitas gambar dari [min, max] ke [0, 255]
    agar kontras menjadi maksimal secara otomatis.
    Rumus: s = (r - min) / (max - min) * 255
    """
    if not cek_gambar(): return

    min_val, max_val = np.min(gray), np.max(gray)  # Nilai pixel paling gelap dan paling terang

    if max_val == min_val:
        # Jika semua pixel sama, tidak ada kontras yang bisa diregangkan
        messagebox.showerror("Error", "Citra tidak memiliki kontras!")
        return

    # Stretching pada grayscale
    gray_hasil = ((gray - min_val) * 255 / (max_val - min_val)).astype(np.uint8)

    # Stretching pada tiap channel RGB secara terpisah
    rgb_hasil = np.zeros_like(gambar)
    for i in range(3):                          # Loop channel: 0=Blue, 1=Green, 2=Red
        ch = gambar[:, :, i]
        mn, mx = np.min(ch), np.max(ch)
        # Jika channel seragam, salin apa adanya; jika tidak, lakukan stretching
        rgb_hasil[:, :, i] = ch if mn == mx else ((ch - mn) * 255 / (mx - mn))
    rgb_hasil = rgb_hasil.astype(np.uint8)

    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    fig.suptitle("Contrast Stretching", fontsize=13, fontweight='bold')

    axes[0,0].imshow(cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)); axes[0,0].set_title("Input"); axes[0,0].axis('off')
    axes[0,1].imshow(gray_hasil, cmap='gray'); axes[0,1].set_title("Gray Hasil"); axes[0,1].axis('off')
    axes[0,2].imshow(cv2.cvtColor(rgb_hasil, cv2.COLOR_BGR2RGB)); axes[0,2].set_title("RGB Hasil"); axes[0,2].axis('off')

    axes[1,0].plot(histogram_manual(gray), color='gray'); axes[1,0].set_title("Hist Input"); axes[1,0].set_xlim([0,255])
    axes[1,1].plot(histogram_manual(gray_hasil), color='steelblue'); axes[1,1].set_title("Hist Gray Hasil"); axes[1,1].set_xlim([0,255])
    axes[1,2].plot(histogram_manual(cv2.cvtColor(rgb_hasil, cv2.COLOR_BGR2GRAY)), color='tomato'); axes[1,2].set_title("Hist RGB Hasil"); axes[1,2].set_xlim([0,255])

    fig.tight_layout()
    tampil_figure(fig)


def hist_equalization():
    """
    Histogram Equalization pada gambar grayscale:
    Mendistribusikan ulang intensitas pixel agar histogram menjadi merata (flat),
    sehingga kontras gambar meningkat secara otomatis.

    Langkah:
    1. Hitung histogram
    2. Hitung CDF (Cumulative Distribution Function) = akumulasi histogram
    3. Normalisasi CDF ke rentang [0, 255]
    4. Gunakan CDF sebagai tabel pemetaan intensitas baru (LUT)
    """
    if not cek_gambar(): return

    hist = histogram_manual(gray)      # Langkah 1: hitung histogram
    cdf  = hist.cumsum()               # Langkah 2: CDF = jumlah kumulatif histogram
    cdf  = (cdf * 255 / cdf[-1]).astype(np.uint8)  # Langkah 3: normalisasi ke [0, 255]

    # Langkah 4: petakan setiap pixel ke nilai baru menggunakan CDF sebagai lookup table
    # cdf[gray] adalah indexing array NumPy, jauh lebih cepat dari loop manual
    hasil = cdf[gray]
    tampil_semua(gambar, hasil.astype(np.uint8), "Histogram Equalization (Gray)")


def hist_equalization_rgb():
    """
    Histogram Equalization pada gambar RGB:
    Proses equalization dilakukan secara terpisah pada tiap channel (B, G, R).
    Berbeda dari equalization grayscale yang hanya memproses satu channel.
    """
    if not cek_gambar(): return

    hasil = np.zeros_like(gambar)  # Buat array kosong berukuran sama dengan gambar asli

    for i in range(3):             # Iterasi channel: 0=Blue, 1=Green, 2=Red
        ch   = gambar[:, :, i]     # Ambil satu channel
        hist = histogram_manual(ch)
        cdf  = hist.cumsum()
        cdf  = (cdf * 255 / cdf[-1]).astype(np.uint8)
        hasil[:, :, i] = cdf[ch]   # Petakan pixel channel ini ke nilai baru

    tampil_semua(gambar, hasil.astype(np.uint8), "Histogram Equalization (RGB)")


# ============================================================
# HISTOGRAM MATCHING
# ============================================================
def histogram_matching():
    """
    Histogram Matching (Specification) pada gambar grayscale:
    Mengubah distribusi intensitas gambar sumber agar menyerupai
    distribusi intensitas gambar referensi.

    Langkah:
    1. Hitung CDF gambar sumber (src) dan gambar referensi (ref)
    2. Untuk setiap intensitas i pada src, cari intensitas j pada ref
       sehingga CDF_ref[j] paling dekat dengan CDF_src[i]
    3. Bangun tabel mapping: intensitas i dipetakan ke j
    4. Terapkan mapping ke seluruh pixel gambar sumber
    """
    if not cek_gambar(): return
    if gambar_ref is None:
        messagebox.showwarning("Warning", "Load gambar referensi dulu!")
        return

    # Konversi kedua gambar ke grayscale
    src = cv2.cvtColor(gambar,     cv2.COLOR_BGR2GRAY)
    ref = cv2.cvtColor(gambar_ref, cv2.COLOR_BGR2GRAY)

    hist_src = histogram_manual(src)
    hist_ref = histogram_manual(ref)

    # Hitung CDF ternormalisasi (dibagi total pixel) sehingga nilainya 0.0 sampai 1.0
    cdf_src = hist_src.cumsum() / hist_src.sum()
    cdf_ref = hist_ref.cumsum() / hist_ref.sum()

    # Buat tabel mapping: untuk tiap intensitas i (0-255) di src,
    # cari intensitas j di ref yang CDF-nya paling dekat dengan CDF src[i]
    mapping = np.array([np.argmin(np.abs(cdf_src[i] - cdf_ref)) for i in range(256)], dtype=np.uint8)

    # Terapkan mapping ke seluruh pixel gambar sumber sekaligus (vectorized indexing)
    hasil = mapping[src].astype(np.uint8)

    # Layout 3 baris x 2 kolom: gambar + histogram untuk input, referensi, dan hasil
    fig, axes = plt.subplots(3, 2, figsize=(9, 8))
    fig.suptitle("Histogram Matching (Grayscale)", fontsize=13, fontweight='bold')

    axes[0,0].imshow(src,   cmap='gray'); axes[0,0].set_title("Input");          axes[0,0].axis('off')
    axes[0,1].plot(hist_src, color='steelblue'); axes[0,1].set_title("Histogram Input"); axes[0,1].set_xlim([0,255])

    axes[1,0].imshow(ref,   cmap='gray'); axes[1,0].set_title("Referensi");      axes[1,0].axis('off')
    axes[1,1].plot(hist_ref, color='seagreen'); axes[1,1].set_title("Histogram Referensi"); axes[1,1].set_xlim([0,255])

    axes[2,0].imshow(hasil, cmap='gray'); axes[2,0].set_title("Hasil Matching"); axes[2,0].axis('off')
    axes[2,1].plot(histogram_manual(hasil), color='tomato'); axes[2,1].set_title("Histogram Hasil"); axes[2,1].set_xlim([0,255])

    fig.tight_layout()
    tampil_figure(fig)


def histogram_matching_rgb():
    """
    Histogram Matching pada gambar RGB:
    Proses matching dilakukan per channel (B, G, R) secara terpisah,
    kemudian channel-channel hasil digabung kembali menjadi gambar RGB.
    """
    if not cek_gambar(): return
    if gambar_ref is None:
        messagebox.showwarning("Warning", "Load gambar referensi dulu!")
        return

    hasil = np.zeros_like(gambar)  # Array hasil berukuran sama dengan gambar asli

    for c in range(3):              # Loop channel: 0=Blue, 1=Green, 2=Red
        src = gambar[:, :, c]       # Channel c dari gambar sumber
        ref = gambar_ref[:, :, c]   # Channel c dari gambar referensi

        # Hitung CDF per channel dan normalisasi ke rentang [0.0, 1.0]
        cdf_src = histogram_manual(src).cumsum()
        cdf_ref = histogram_manual(ref).cumsum()
        cdf_src = cdf_src / cdf_src[-1]
        cdf_ref = cdf_ref / cdf_ref[-1]

        # Buat tabel mapping untuk channel ini
        mapping = np.array([np.argmin(np.abs(cdf_src[i] - cdf_ref)) for i in range(256)], dtype=np.uint8)

        # Terapkan mapping ke channel c
        hasil[:, :, c] = mapping[src]

    hasil = hasil.astype(np.uint8)

    fig, axes = plt.subplots(3, 2, figsize=(9, 8))
    fig.suptitle("Histogram Matching (RGB)", fontsize=13, fontweight='bold')

    axes[0,0].imshow(cv2.cvtColor(gambar,     cv2.COLOR_BGR2RGB)); axes[0,0].set_title("Input");          axes[0,0].axis('off')
    axes[0,1].plot(histogram_manual(cv2.cvtColor(gambar,     cv2.COLOR_BGR2GRAY)), color='steelblue'); axes[0,1].set_title("Histogram Input"); axes[0,1].set_xlim([0,255])

    axes[1,0].imshow(cv2.cvtColor(gambar_ref, cv2.COLOR_BGR2RGB)); axes[1,0].set_title("Referensi");       axes[1,0].axis('off')
    axes[1,1].plot(histogram_manual(cv2.cvtColor(gambar_ref, cv2.COLOR_BGR2GRAY)), color='seagreen');  axes[1,1].set_title("Histogram Referensi"); axes[1,1].set_xlim([0,255])

    axes[2,0].imshow(cv2.cvtColor(hasil,      cv2.COLOR_BGR2RGB)); axes[2,0].set_title("Hasil Matching");  axes[2,0].axis('off')
    axes[2,1].plot(histogram_manual(cv2.cvtColor(hasil,      cv2.COLOR_BGR2GRAY)), color='tomato');    axes[2,1].set_title("Histogram Hasil"); axes[2,1].set_xlim([0,255])

    fig.tight_layout()
    tampil_figure(fig)


# ============================================================
# GUI: INISIALISASI WINDOW UTAMA
# ============================================================
root = Tk()                               # Buat jendela utama aplikasi Tkinter
root.title("Pengolahan Citra Digital")   # Judul yang muncul di title bar
root.geometry("1100x720")                # Ukuran awal jendela: lebar 1100 x tinggi 720 piksel
root.configure(bg="#1e1e2e")             # Warna background jendela utama (biru tua gelap)

# ── Konstanta Warna & Font ──
BG       = "#1e1e2e"   # Background utama (area canvas)
PANEL_BG = "#2a2a3e"   # Background sidebar dan info bar (sedikit lebih terang dari BG)
BTN_BG   = "#3d3d5c"   # Background tombol dalam kondisi normal
BTN_FG   = "#e0e0ff"   # Warna teks tombol
BTN_ACT  = "#5252a0"   # Background tombol saat di-hover (lebih terang)
ACCENT   = "#7c7cff"   # Warna aksen untuk judul dan header grup (ungu muda)
FG       = "#e0e0ff"   # Warna teks umum
FONT     = ("Segoe UI", 10)           # Font untuk tombol dan label biasa
FONT_B   = ("Segoe UI", 10, "bold")   # Font tebal untuk header grup


# ============================================================
# GUI: SIDEBAR KIRI (SCROLLABLE)
# ============================================================
# Sidebar dibangun dengan 3 lapisan:
#   sidebar_outer (Frame luar)
#     -> sidebar_canvas (Canvas sebagai viewport)  +  sidebar_scroll (Scrollbar)
#       -> frame_left (Frame berisi semua tombol, ditempel di dalam canvas)
# Teknik ini adalah cara standar membuat frame scrollable di Tkinter

sidebar_outer = Frame(root, bg=PANEL_BG, width=220)
sidebar_outer.pack(side=LEFT, fill=Y)   # Menempel di sisi kiri, mengisi tinggi penuh
sidebar_outer.pack_propagate(False)     # Larang frame mengecil mengikuti ukuran kontennya

# Canvas berfungsi sebagai viewport yang bisa di-scroll secara vertikal
sidebar_canvas = Canvas(sidebar_outer, bg=PANEL_BG, highlightthickness=0, width=210)

# Scrollbar vertikal yang terhubung dengan sidebar_canvas
sidebar_scroll = Scrollbar(sidebar_outer, orient=VERTICAL, command=sidebar_canvas.yview)

# Hubungkan canvas ke scrollbar: posisi scrollbar mengikuti posisi tampilan canvas
sidebar_canvas.configure(yscrollcommand=sidebar_scroll.set)

sidebar_scroll.pack(side=RIGHT, fill=Y)               # Scrollbar menempel di kanan sidebar
sidebar_canvas.pack(side=LEFT, fill=BOTH, expand=True)  # Canvas mengisi sisa ruang sidebar

# frame_left adalah frame sesungguhnya yang berisi semua tombol
# Ditempelkan ke canvas menggunakan create_window (bukan pack/grid biasa)
frame_left     = Frame(sidebar_canvas, bg=PANEL_BG, padx=10, pady=10)
sidebar_window = sidebar_canvas.create_window((0, 0), window=frame_left, anchor=NW)
# anchor=NW berarti frame_left dimulai dari pojok kiri atas (North-West) canvas


# ── Callback untuk scrollable sidebar ──

def _on_frame_configure(e):
    """
    Dipanggil setiap kali ukuran frame_left berubah (misalnya saat tombol baru ditambahkan).
    Memperbarui scrollregion agar scroll mencakup seluruh konten frame_left.
    bbox("all") mengembalikan bounding box keseluruhan konten canvas.
    """
    sidebar_canvas.configure(scrollregion=sidebar_canvas.bbox("all"))

def _on_canvas_configure(e):
    """
    Dipanggil saat lebar canvas berubah (misalnya saat jendela di-resize).
    Memastikan lebar frame_left selalu sama dengan lebar canvas.
    """
    sidebar_canvas.itemconfig(sidebar_window, width=e.width)

def _on_mousewheel(e):
    """
    Dipanggil saat roda mouse diputar di atas area sidebar.
    e.delta bernilai positif (scroll ke atas) atau negatif (scroll ke bawah).
    Dibagi 120 karena satu klik roda mouse = 120 unit delta pada Windows.
    Nilai -1 membalik arah agar scroll terasa natural.
    """
    sidebar_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")

# Daftarkan callback ke event yang sesuai
frame_left.bind("<Configure>",     _on_frame_configure)   # Saat konten frame berubah ukuran
sidebar_canvas.bind("<Configure>", _on_canvas_configure)  # Saat canvas berubah ukuran
sidebar_canvas.bind("<MouseWheel>", _on_mousewheel)       # Scroll di area kosong canvas
frame_left.bind("<MouseWheel>",    _on_mousewheel)        # Scroll di area frame


# ============================================================
# GUI: AREA KANAN (INFO BAR + CANVAS GAMBAR + STATUS BAR)
# ============================================================
frame_right = Frame(root, bg=BG)
frame_right.pack(side=RIGHT, fill=BOTH, expand=True)  # Mengisi semua sisa ruang di kanan

# ── Info bar (atas): menampilkan nama file yang sedang aktif ──
frame_info = Frame(frame_right, bg=PANEL_BG, pady=6, padx=10)
frame_info.pack(side=TOP, fill=X)  # Menempel di atas, lebar penuh

label_info = Label(frame_info, text="Belum ada gambar yang dimuat", bg=PANEL_BG, fg=ACCENT, font=FONT)
label_info.pack(side=LEFT)   # Nama gambar utama di sisi kiri info bar

label_ref = Label(frame_info, text="Referensi: -", bg=PANEL_BG, fg="#aaaacc", font=FONT)
label_ref.pack(side=RIGHT)   # Nama gambar referensi di sisi kanan info bar

# ── Area canvas: tempat figure matplotlib ditampilkan ──
frame_canvas = Frame(frame_right, bg=BG)
frame_canvas.pack(fill=BOTH, expand=True, padx=6, pady=6)  # Mengisi area utama secara maksimal

# Placeholder teks yang ditampilkan sebelum gambar di-load
placeholder = Label(frame_canvas, text="<- Load gambar untuk mulai",
                    bg=BG, fg="#555577", font=("Segoe UI", 14))
placeholder.pack(expand=True)  # Ditampilkan di tengah area canvas

# ── Status bar (bawah): menampilkan pesan singkat tentang status terakhir ──
status_var = StringVar(value="Siap")  # StringVar agar nilainya bisa diubah dari fungsi lain
status_bar = Label(frame_right, textvariable=status_var, bg=PANEL_BG, fg="#888899",
                   font=("Segoe UI", 9), anchor=W, padx=10, pady=4)
status_bar.pack(side=BOTTOM, fill=X)  # Menempel di bawah, lebar penuh


# ============================================================
# GUI: FUNGSI HELPER BUAT TOMBOL SIDEBAR
# ============================================================
def buat_tombol(parent, teks, cmd, grup=False):
    """
    Membuat satu widget di dalam sidebar:
    - grup=True  -> buat Label sebagai header/pemisah kategori (tidak bisa diklik)
    - grup=False -> buat Button yang bisa diklik dan punya efek hover warna

    Semua widget di-bind ke _on_mousewheel agar scroll tetap bekerja
    meskipun kursor berada di atas tombol atau label.
    """
    if grup:
        # Header kategori: hanya teks aksen, tidak dapat diklik
        lbl = Label(parent, text=teks, bg=PANEL_BG, fg=ACCENT, font=FONT_B, anchor=W)
        lbl.pack(fill=X, pady=(10, 2))       # Beri jarak atas lebih besar sebagai pemisah
        lbl.bind("<MouseWheel>", _on_mousewheel)  # Scroll tetap aktif saat hover di label
        return

    # Tombol aksi yang dapat diklik
    btn = Button(parent, text=teks, command=cmd,
                 bg=BTN_BG, fg=BTN_FG, font=FONT,
                 relief=FLAT, bd=0, padx=8, pady=5,      # FLAT: tidak ada border timbul
                 activebackground=BTN_ACT, activeforeground=FG,
                 anchor=W,           # Teks rata kiri di dalam tombol
                 cursor="hand2")     # Kursor berubah menjadi ikon tangan saat hover
    btn.pack(fill=X, pady=2)         # Isi lebar penuh sidebar dengan jarak vertikal 2px

    # Efek hover: ubah warna background saat mouse masuk atau keluar tombol
    btn.bind("<Enter>",      lambda e: btn.config(bg=BTN_ACT))   # Mouse masuk: lebih terang
    btn.bind("<Leave>",      lambda e: btn.config(bg=BTN_BG))    # Mouse keluar: kembali normal
    btn.bind("<MouseWheel>", _on_mousewheel)                      # Scroll tetap aktif


# ============================================================
# GUI: ISI SIDEBAR (JUDUL + SEMUA TOMBOL)
# ============================================================

# Judul aplikasi di bagian paling atas sidebar
Label(frame_left, text="Pengolahan Citra", bg=PANEL_BG, fg=FG,
      font=("Segoe UI", 11, "bold"), pady=8).pack(fill=X)

# Garis pemisah horizontal di bawah judul
ttk.Separator(frame_left, orient=HORIZONTAL).pack(fill=X, pady=4)

# ── Grup FILE ──
buat_tombol(frame_left, "-- FILE --",       None,           grup=True)
buat_tombol(frame_left, "Load Gambar",      load_gambar)    # Membuka gambar utama
buat_tombol(frame_left, "Load Referensi",   load_referensi) # Membuka gambar referensi

# ── Grup HISTOGRAM ──
buat_tombol(frame_left, "-- HISTOGRAM --",        None,                   grup=True)
buat_tombol(frame_left, "Histogram RGB",           histogram_rgb)          # Histogram per channel R, G, B
buat_tombol(frame_left, "Equalization Gray",       hist_equalization)      # Equalization pada grayscale
buat_tombol(frame_left, "Equalization RGB",        hist_equalization_rgb)  # Equalization per channel RGB
buat_tombol(frame_left, "Matching Gray",           histogram_matching)     # Matching distribusi grayscale
buat_tombol(frame_left, "Matching RGB",            histogram_matching_rgb) # Matching distribusi per channel RGB

# ── Grup TRANSFORMASI ──
buat_tombol(frame_left, "-- TRANSFORMASI --", None,              grup=True)
buat_tombol(frame_left, "Negatif",            negatif)           # Inversi intensitas pixel
buat_tombol(frame_left, "Balikan Negatif",    balik_negatif)     # Negatif dibalik = kembali ke asli
buat_tombol(frame_left, "Brightness",         brightness)        # Tambah atau kurangi kecerahan
buat_tombol(frame_left, "Log Transform",      log_transform)     # Transformasi logaritmik
buat_tombol(frame_left, "Gamma",              gamma_transform)   # Koreksi gamma (power-law)
buat_tombol(frame_left, "Contrast Stretch",   contrast_stretch)  # Peregangan kontras


# ============================================================
# JALANKAN APLIKASI
# ============================================================
root.mainloop()
# mainloop() memulai event loop Tkinter.
# Aplikasi akan terus berjalan dan merespons interaksi user
# (klik tombol, scroll, input, dll.) sampai jendela ditutup oleh user.
