"""
Запись .bag-файла с Intel RealSense T265 для последующей обработки
в stereo_pipeline.py --mode t265.

Использование:
    python record_t265.py --output rec.bag --duration 60

Сценарий записи:
    Первые 30 секунд держите камеру на штативе или на столе неподвижно —
    эта часть нужна для расчёта темпоральной стабильности алгоритмов.
    Следующие 30 секунд можно медленно перемещать камеру по комнате,
    чтобы посмотреть, как алгоритмы справляются с разными расстояниями
    и углами.

Что записывается:
    - fisheye 1 (левая монохромная камера T265)
    - fisheye 2 (правая монохромная камера T265)
    - заводская калибровка (intrinsics + extrinsics) — автоматически из EEPROM

Требования:
    pip install pyrealsense2
    USB 3.0 порт и кабель.

Замечание про версии: для записи живого устройства нужна версия SDK,
поддерживающая ваш экземпляр T265. Если pip-версия pyrealsense2 не
видит камеру (T265 снят с производства, поддержка в свежих сборках
ограничена), альтернатива — записать .bag через GUI-утилиту
realsense-viewer из SDK 2.40.0, дальше stereo_pipeline.py его прочитает
любой версией pyrealsense2.
"""

import argparse
import sys
import time

import cv2
import numpy as np


def record(output_path: str, duration_s: float, preview: bool = True):
    try:
        import pyrealsense2 as rs
    except ImportError:
        print("[ОШИБКА] pyrealsense2 не установлен.")
        print("Установите: pip install pyrealsense2")
        sys.exit(1)

    pipeline = rs.pipeline()
    config = rs.config()

    # Включаем оба fisheye-потока (T265 не имеет depth/RGB)
    config.enable_stream(rs.stream.fisheye, 1)
    config.enable_stream(rs.stream.fisheye, 2)

    # Включаем запись в .bag — она сохранит и кадры, и калибровку
    config.enable_record_to_file(output_path)

    print(f"Подключение к T265, запись в {output_path}...")
    try:
        profile = pipeline.start(config)
    except RuntimeError as e:
        print(f"[ОШИБКА] Не удалось подключиться к камере: {e}")
        print("Проверьте, что камера подключена к USB 3.0 и видна в realsense-viewer.")
        sys.exit(1)

    # Информация о камере
    dev = profile.get_device()
    print(f"Устройство: {dev.get_info(rs.camera_info.name)}")
    print(f"Серийный №: {dev.get_info(rs.camera_info.serial_number)}")
    print(f"Прошивка:   {dev.get_info(rs.camera_info.firmware_version)}")

    print("\n=== СЦЕНАРИЙ ЗАПИСИ ===")
    print(f"Длительность: {duration_s:.0f} секунд")
    print("ESC — досрочно остановить запись")
    print()
    print("Рекомендуется:")
    print(f"  0..{int(duration_s/2)} с    — камера НЕПОДВИЖНА (на штативе/столе)")
    print(f"  {int(duration_s/2)}..{int(duration_s)} с   — медленное движение по комнате")
    print()
    input("Нажмите Enter для старта...")

    t0 = time.perf_counter()
    n_frames = 0
    try:
        while True:
            elapsed = time.perf_counter() - t0
            if elapsed >= duration_s:
                break

            try:
                frames = pipeline.wait_for_frames(timeout_ms=1000)
            except RuntimeError:
                continue

            f1 = frames.get_fisheye_frame(1)
            f2 = frames.get_fisheye_frame(2)
            if not f1 or not f2:
                continue

            n_frames += 1

            if preview:
                img1 = np.asanyarray(f1.get_data())
                img2 = np.asanyarray(f2.get_data())

                # На превью прячем подписи в углах
                h = img1.shape[0]
                phase = "СТАТИКА" if elapsed < duration_s / 2 else "ДВИЖЕНИЕ"
                label = f"{phase} | t={elapsed:5.1f}/{duration_s:.0f}s | f={n_frames} | fps={n_frames/max(elapsed, 1e-3):.1f}"
                preview_img = np.hstack([img1, img2])
                preview_img = cv2.cvtColor(preview_img, cv2.COLOR_GRAY2BGR)
                cv2.putText(preview_img, label, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0), 2)
                cv2.imshow("T265 Recording (ESC to stop)", preview_img)
                if cv2.waitKey(1) == 27:
                    print("\nПрервано пользователем")
                    break
    finally:
        pipeline.stop()
        if preview:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t0
    print(f"\nЗаписано: {n_frames} кадров за {elapsed:.1f} с "
          f"({n_frames/max(elapsed, 1e-3):.1f} fps)")
    print(f"Файл: {output_path}")
    print(f"\nДля обработки запустите:")
    print(f"  python stereo_pipeline.py --mode t265 --bag {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Запись .bag с Intel RealSense T265")
    parser.add_argument("--output", "-o", type=str, default="record.bag",
                        help="Имя выходного .bag-файла")
    parser.add_argument("--duration", "-d", type=float, default=60.0,
                        help="Длительность записи в секундах")
    parser.add_argument("--no-preview", action="store_true",
                        help="Не показывать окно превью (полезно для headless)")
    args = parser.parse_args()
    record(args.output, args.duration, preview=not args.no_preview)