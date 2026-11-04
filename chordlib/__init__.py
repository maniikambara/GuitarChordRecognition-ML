"""chordlib

Pustaka inti proyek Klasifikasi Kunci Gitar (KNN dan SVM pada fitur Chroma dan
MFCC). Seluruh notebook dan aplikasi Streamlit mengimpor paket ini agar pra
pemrosesan, ekstraksi fitur, dan prediksi memakai kode yang sama persis pada
saat pelatihan maupun pada saat aplikasi dijalankan.

Modul per tahap (NF-07 laporan):

    config          konfigurasi, jalur berkas, dan utilitas JSON
    data_loader     pemuatan dataset, label kunci, sesi rekaman, dan sumber rekaman
    preprocessing   pra pemrosesan audio
    features        ekstraksi fitur chroma dan MFCC
    model           pembagian data, KNN dan SVM, GridSearchCV, berkas model
    evaluation      metrik, pasangan tertukar, model terbaik, derau, uji 5x2 cv
    database        basis data SQLite sesuai ERD laporan
    service         validasi unggahan dan layanan prediksi
    visualization   fungsi plot

Pemakaian: `import chordlib as cl`, lalu misalnya `cl.load_dataset()`.
"""

from .config import *  # noqa: F401,F403
from .preprocessing import *  # noqa: F401,F403
from .features import *  # noqa: F401,F403
from .data_loader import *  # noqa: F401,F403
from .model import *  # noqa: F401,F403
from .evaluation import *  # noqa: F401,F403
from .database import *  # noqa: F401,F403
from .service import *  # noqa: F401,F403
from .visualization import *  # noqa: F401,F403
