# Federated Learning cho He thong Phat hien Xam nhap IoT

## Gioi thieu

Du an nay xay dung mot he thong phat hien xam nhap (Intrusion Detection System - IDS) dua tren Federated Learning (Hoc Lien hop) cho cac thiet bi IoT. He thong su dung bo du lieu N-BaIoT de huan luyen mo hinh phat hien cac cuoc tan cong mang tren cac thiet bi IoT ma khong can chia se du lieu giua cac thiet bi.

### Diem noi bat

- **Federated Learning**: Huan luyen mo hinh phan tan tren 9 thiet bi IoT ma khong can chia se du lieu
- **Bao mat du lieu**: Du lieu cua moi thiet bi chi duoc luu tru tai dia phuong
- **FedAvg**: Su dung thuat toan Federated Averaging de tong hop mo hinh
- **So sanh**: Cung cap ket qua huan luyen tap trung de so sanh voi huan luyen lien hop

## Bo du lieu N-BaIoT

Bo du lieu N-BaIoT (Network-Based Anomaly detection for IoT) bao gom du lieu luu luong mang tu 9 thiet bi IoT:

- **So luong thiet bi**: 9 thiet bi IoT khac nhau
- **Dac trung**: 115 dac trung duoc trich xuat tu cac goi tin mang
- **Phan loai**: Nhi phan (binh thuong vs tan cong)
- **Loai tan cong**: Mirai va BASHLITE/Gafgyt botnets
  - Mirai: ack, scan, syn, udp, udpplain
  - Gafgyt: combo, junk, scan, tcp, udp

### Tham khao bo du lieu

- Kaggle: https://www.kaggle.com/datasets/mkashifn/nbaiot-dataset
- Bai bao goc: Meidan, Y., et al. "N-BaIoT: Network-Based Detection of IoT Botnet Attacks Using Deep Autoencoders." IEEE Pervasive Computing, 2018.

## Cau truc du an

```
federated-ids/
├── README.md                 # Tai lieu du an (file nay)
├── requirements.txt          # Cac thu vien can thiet
├── download_data.py          # Script tai bo du lieu tu Kaggle
├── data/                     # Thu muc chua du lieu (khong duoc commit)
├── src/
│   ├── __init__.py
│   ├── config.py             # Cac tham so cau hinh
│   ├── dataset.py            # Tai va tien xu ly du lieu
│   ├── model.py              # Mo hinh mang Neural Network (PyTorch)
│   ├── client.py             # Flower FL client
│   ├── server.py             # Flower FL server voi FedAvg
│   └── utils.py              # Cac ham tien ich (metrics, do thi)
├── run_simulation.py         # Script chinh chay FL simulation
└── run_centralized.py        # Huan luyen tap trung de so sanh
```

## Cai dat

### Yeu cau he thong

- Python 3.11 tro len
- pip (Python package manager)

### Buoc 1: Tao moi truong ao (khuyen nghi)

```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
# hoac
venv\Scripts\activate     # Windows
```

### Buoc 2: Cai dat cac thu vien

```bash
pip install -r requirements.txt
```

### Buoc 3: Tai bo du lieu

```bash
python download_data.py
```

**Luu y**: Ban can co tai khoan Kaggle va API key. Xem huong dan tai:
https://www.kaggle.com/settings -> API -> Create New Token

Neu khong tai duoc tu dong, ban co the tai thu cong:
1. Truy cap https://www.kaggle.com/datasets/mkashifn/nbaiot-dataset
2. Nhan nut "Download"
3. Giai nen file ZIP vao thu muc `data/`

## Cach su dung

### Chay Federated Learning Simulation

```bash
python run_simulation.py
```

Script nay se:
1. Tai du lieu tu 9 thiet bi IoT
2. Tao 9 FL client (moi client dai dien mot thiet bi)
3. Chay huan luyen lien hop voi FedAvg trong 10 vong
4. Hien thi ket qua va luu do thi

### Chay huan luyen tap trung (baseline)

```bash
python run_centralized.py
```

Script nay se:
1. Gop du lieu tu tat ca cac thiet bi
2. Huan luyen mo hinh tren toan bo du lieu
3. Cung cap ket qua de so sanh voi FL

## Cau hinh

Cac tham so co the dieu chinh trong `src/config.py`:

| Tham so | Gia tri mac dinh | Mo ta |
|---------|------------------|-------|
| NUM_CLIENTS | 9 | So luong client (thiet bi IoT) |
| NUM_ROUNDS | 10 | So vong huan luyen FL |
| LOCAL_EPOCHS | 5 | So epoch huan luyen cuc bo moi vong |
| BATCH_SIZE | 64 | Kich thuoc batch |
| LEARNING_RATE | 0.001 | Toc do hoc |
| INPUT_DIM | 115 | So dac trung dau vao |
| HIDDEN_DIMS | [64, 32] | Kich thuoc cac tang an |
| DROPOUT_RATE | 0.3 | Ty le dropout |
| TEST_SPLIT | 0.2 | Ty le du lieu kiem tra |

## Kien truc mo hinh

Mo hinh Neural Network su dung kien truc feedforward don gian:

```
Input (115 features)
    |
Linear(115, 64) -> ReLU -> Dropout(0.3)
    |
Linear(64, 32) -> ReLU -> Dropout(0.3)
    |
Linear(32, 1) -> Sigmoid
    |
Output (xac suat tan cong)
```

## Ket qua ky vong

Khi chay voi cau hinh mac dinh, ban co the ky vong:

- **Federated Learning**:
  - Accuracy: ~95-99%
  - F1-Score: ~95-99%
  - Thoi gian huan luyen: phu thuoc vao phan cung

- **Centralized Training**:
  - Accuracy: ~97-99%
  - F1-Score: ~97-99%

**Luu y**: Ket qua cu the co the thay doi tuy thuoc vao:
- Phan cung su dung
- Phien ban thu vien
- Random seed

## Cong nghe su dung

- **PyTorch**: Framework deep learning
- **Flower (flwr)**: Framework Federated Learning
- **scikit-learn**: Tien xu ly du lieu va danh gia
- **pandas/numpy**: Xu ly du lieu
- **matplotlib/seaborn**: Truc quan hoa ket qua

## Tham khao

1. McMahan, B., et al. "Communication-Efficient Learning of Deep Networks from Decentralized Data." AISTATS, 2017. (FedAvg)
2. Meidan, Y., et al. "N-BaIoT: Network-Based Detection of IoT Botnet Attacks Using Deep Autoencoders." IEEE Pervasive Computing, 2018.
3. Beutel, D.J., et al. "Flower: A Friendly Federated Learning Framework." arXiv preprint arXiv:2007.14390, 2020.
4. Nguyen, T.D., et al. "DIoT: A Federated Self-learning Anomaly Detection System for IoT." IEEE ICDCS, 2019.

## Giay phep

Du an nay duoc phat trien cho muc dich hoc tap va nghien cuu.
