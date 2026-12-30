import argparse
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PYTHON_EXE = sys.executable

LOG_PATH = BASE_DIR / "log_demo.csv"


def run_step(label: str, cmd: list[str], allow_interrupt: bool = False) -> bool:
    """Menjalankan satu perintah eksternal dan mengembalikan True jika sukses."""
    print(f"\n{'=' * 60}")
    print(f"[STEP] {label}")
    print(f"[CMD ] {' '.join(cmd)}")
    print(f"{'=' * 60}")
    try:
        result = subprocess.run(cmd, cwd=BASE_DIR, check=False)
        if result.returncode != 0:
            print(f"[ERROR] Tahap '{label}' berhenti dengan kode keluar {result.returncode}.")
            return False
        print(f"[OK] Tahap '{label}' selesai.")
        return True
    except KeyboardInterrupt:
        if allow_interrupt:
            print(f"\n[INFO] Tahap '{label}' dihentikan oleh pengguna (Ctrl+C). Lanjut ke tahap berikutnya...")
            return True
        print(f"\n[INFO] Eksekusi dihentikan oleh pengguna.")
        sys.exit(0)
    except FileNotFoundError:
        print(f"[ERROR] Perintah tidak ditemukan: {cmd[0]}. Pastikan dependensi sudah terpasang.")
        return False


def check_script(filename: str) -> Path | None:
    path = BASE_DIR / filename
    if not path.exists():
        print(f"[WARNING] File '{filename}' tidak ditemukan di {BASE_DIR}.")
        return None
    return path


def main():
    parser = argparse.ArgumentParser(description="Jalankan seluruh pipeline NLP dalam satu file.")
    parser.add_argument("--skip-online", action="store_true", help="Lewati tahap Streamlit online_app.py.")
    parser.add_argument("--only-app", action="store_true", help="Hanya jalankan aplikasi online Streamlit.")
    parser.add_argument("--only-retrain", action="store_true", help="Hanya jalankan retrain_feedback.py.")
    args = parser.parse_args()

    # Mode pintas: hanya jalankan aplikasi online
    if args.only_app:
        if check_script("Online--UAS.py"):
            run_step(
                "Pipeline Online (Streamlit)",
                [PYTHON_EXE, "-m", "streamlit", "run", "Online--UAS.py"],
                allow_interrupt=True,
            )
        return

    # Mode pintas: hanya jalankan retrain feedback
    if args.only_retrain:
        if check_script("retrain_feedback.py"):
            run_step("Retrain Feedback (v1 -> v2)", [PYTHON_EXE, "retrain_feedback.py"])
        return

    # 1. Preprocessing & Split (UTS)
    if check_script("Preprocessing.py"):
        if not run_step("1. Preprocessing & Split (Preprocessing.py)", [PYTHON_EXE, "Preprocessing.py"]):
            sys.exit(1)

    # 2. Pipeline Offline (Training, Evaluasi, Simpan models/v1)
    if check_script("Offline--UAS.py"):
        if not run_step("2. Pipeline Offline (Offline--UAS.py)", [PYTHON_EXE, "Offline--UAS.py"]):
            sys.exit(1)

    # 3. Pipeline Online (Streamlit App)
    if not args.skip_online and check_script("Online--UAS.py"):
        print("\n[INFO] Aplikasi Streamlit akan berjalan di browser.")
        print("[INFO] Tekan Ctrl+C di terminal jika sudah selesai mencoba & menyimpan umpan balik ke log_demo.csv.")
        run_step(
            "3. Pipeline Online (streamlit run Online--UAS.py)",
            [PYTHON_EXE, "-m", "streamlit", "run", "Online--UAS.py"],
            allow_interrupt=True,
        )

    # 4. Retrain Feedback (v1 -> v2)
    if check_script("retrain_feedback.py"):
        if LOG_PATH.exists():
            jawab = input("\n[?] Terdeteksi log_demo.csv. Jalankan retrain_feedback.py sekarang? (y/n) [y]: ").strip().lower()
            if jawab in ("", "y", "yes"):
                run_step("4. Retrain Feedback (retrain_feedback.py)", [PYTHON_EXE, "retrain_feedback.py"])
            else:
                print("[INFO] Tahap retrain_feedback.py dilewati.")
        else:
            print("\n[INFO] Belum ada log_demo.csv ditemukan; tahap retrain_feedback.py dilewati.")
            print("[INFO] Setelah memberi koreksi di aplikasi, jalankan ulang dengan: py main.py --only-retrain")

    print("\n[SELESAI] Seluruh rangkaian pipeline telah dijalankan.")


if __name__ == "__main__":
    main()