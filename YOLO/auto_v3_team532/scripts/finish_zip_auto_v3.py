"""Hoàn tất zip Auto V3 bị dừng giữa chừng: giữ entry đã ghi đủ, ghi phần còn thiếu.
Nhãn được ghi từ samples.csv (writestr) thay vì mở 61k file nhỏ."""
import os, struct, sys, zipfile, time
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ROOT = "data/processed"; DS = "asl_yolo11n_team532_auto_v3"
OUT = "exports/auto_v3_team532/asl_yolo11n_team532_auto_v3.zip"

size = os.path.getsize(OUT); infos = []; end = 0
with open(OUT, "rb") as f:
    while True:
        h = f.read(30)
        if len(h) < 30 or h[:4] != b"PK\x03\x04": break
        (_, _, flag, method, mtime, mdate, crc, csize, usize, nlen, xlen) = struct.unpack("<IHHHHHIIIHH", h)
        name = f.read(nlen).decode("utf-8" if flag & 0x800 else "cp437"); f.read(xlen)
        off = f.tell() - 30 - nlen - xlen
        if flag & 0x08 or method != 0 or f.tell() + csize > size: break
        f.seek(csize, 1)
        zi = zipfile.ZipInfo(name, ((mdate >> 9) + 1980, (mdate >> 5) & 15, mdate & 31, mtime >> 11, (mtime >> 5) & 63, (mtime & 31) * 2))
        zi.header_offset, zi.CRC, zi.compress_size, zi.file_size, zi.flag_bits = off, crc, csize, usize, flag
        zi.compress_type = 0; zi.external_attr = 0o644 << 16; zi.create_system = 0
        infos.append(zi); end = f.tell()
print("giữ lại", len(infos), "entry, tới byte", end)

samples = pd.read_csv(os.path.join(ROOT, DS, "samples.csv"), keep_default_na=False)
expected = [os.path.join(DS, n).replace("\\", "/") for n in ("data.yaml", "samples.csv", "summary.json")]
expected += [f"{DS}/{p}" for p in samples.image]
labels = {f"{DS}/{p}": (f"{c} {b}\n" if b else "") for p, c, b in zip(samples.label_file, samples.class_id, samples.box)}
have = {zi.filename for zi in infos}
with open(OUT, "r+b") as f:
    f.seek(end); f.truncate()
    z = zipfile.ZipFile(f, "w", zipfile.ZIP_STORED)
    for zi in infos:
        z.filelist.append(zi); z.NameToInfo[zi.filename] = zi
    t = time.time(); n = 0
    for name in expected:
        if name not in have:
            z.write(os.path.join(ROOT, name), name); n += 1
    print("ghi thêm", n, "ảnh/tệp gốc", round(time.time() - t), "s")
    for name, text in labels.items():
        if name not in have:
            z.writestr(name, text)
    z.close()
z = zipfile.ZipFile(OUT); names = z.namelist()
print("tổng entry", len(names), "trùng", len(names) - len(set(names)), "kích thước", round(os.path.getsize(OUT) / 1e9, 3), "GB")
print("CRC lỗi:", z.testzip() if "--test" in sys.argv else "bỏ qua")
