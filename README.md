Micro-Adaptation Mapping AI
============================

Zaman serilerinde **mikro-adaptasyon** (yavaş ve ince kaymalar) örüntülerini tespit etmeye odaklı,
Transformer tabanlı deneysel bir projedir. Varsayılan kurulumda sentetik veriler üretir; gerçek
hasta verisi kullanıma hazır değildir.

## İçerik

- `src/micro_adaptation/data.py`: Sentetik zaman serisi veri üretimi ve yükleme yardımcıları
- `src/micro_adaptation/features.py`: Rolling istatistikler ve drift özellikleri (eğitimde varsayılan olarak kullanılır: rolling mean-shift + variance)
- `src/micro_adaptation/model.py`: Mikro-adaptasyon odaklı Transformer modeli
- `src/micro_adaptation/train.py`: Eğitim döngüsü (train/validation ayrımı, model kaydetme)
- `src/micro_adaptation/evaluate.py`: Temel metrik ve görselleştirme yardımcıları
- `src/micro_adaptation/detect_and_map.py`: **Mikro-adaptasyon tespiti ve haritalama** (zaman serisi + tahmin + odak haritası → `outputs/micro_adaptation_map.png`)
- `src/micro_adaptation/api.py`: Eğitilmiş modeli FastAPI ile servis etme iskeleti
- `tests/`: Veri, özellik ve model için temel testler
- `ethics/ETHICS.md`: Etik kullanım notları

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows PowerShell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Hızlı Başlangıç

**Tek komutla pipeline:** `python run.py --quick` (5 epoch) veya `python run.py` (20 epoch).

1. **Sentetik veri üret**

```bash
python -m src.micro_adaptation.data --output data/synthetic_micro_adaptation.csv
```

2. **Modeli eğit**

```bash
python -m src.micro_adaptation.train ^
  --data-path data/synthetic_micro_adaptation.csv ^
  --epochs 20 ^
  --seq-len 32 ^
  --batch-size 64
```
Varsayılan: rolling mean-shift ve variance ile 3 kanal. Sadece ham sinyal: `--no-features`.

3. **Basit değerlendirme / görselleştirme**

```bash
python -m src.micro_adaptation.evaluate --data-path data/synthetic_micro_adaptation.csv
```

4. **API’yi başlat (isteğe bağlı)**

```bash
python -m uvicorn src.micro_adaptation.api:app --reload --host 127.0.0.1 --port 8000
```
- Dokümantasyon: http://127.0.0.1:8000/docs | Sağlık: GET `/health`, GET `/ready`

## Etik

Bu proje **araştırma ve deneysel modelleme** amaçlıdır:

- Gerçek hasta verisi içermez
- Klinik karar destek sistemi değildir
- Herhangi bir tanı / tedavi önerisi sunmaz

Ayrıntılar için `ethics/ETHICS.md` dosyasına bakınız.

