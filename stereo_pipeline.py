"""
Конвейер обработки стереоизображений в реальном времени.
Выпускная квалификационная работа — Бугров Е.П.

Программа реализует полный конвейер обработки стереоизображений в двух режимах:

  --mode kitti  — эксперимент на датасете KITTI Stereo 2015 (есть эталон GT)
  --mode t265   — эксперимент на записи с камеры Intel RealSense T265 (без GT)

Этапы конвейера (общие для обоих режимов):
  1. Загрузка стереопары (KITTI PNG / T265 .bag)
  2. Ректификация (для T265: fisheye → pinhole; для KITTI пропускается)
  3. Преобразование в градации серого
  4. Сопоставление (BM, SGBM-8dir, SGBM-HH, ± WLS)
  5. Постобработка диспаратности (медиана / билатерал / WLS)
  6. Замер метрик точности (только KITTI), плотности, LR-консистентности,
     гладкости, темпоральной стабильности (только T265 на статичном участке)
  7. Сохранение карт диспаратности и сводного отчёта

Использование:
  python stereo_pipeline.py --mode kitti --data_dir ./kitti_stereo/training
  python stereo_pipeline.py --mode t265  --bag ./record_20260421.bag
"""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np


# ============================================================================
# Класс для измерения времени этапов конвейера
# ============================================================================

class StageTimer:
    """Замеряет время выполнения каждого этапа конвейера."""

    def __init__(self):
        self.stages = {}
        self._current_stage = None
        self._start_time = None

    def start(self, stage_name: str):
        self._current_stage = stage_name
        self._start_time = time.perf_counter()

    def stop(self):
        if self._current_stage is None:
            return
        elapsed = (time.perf_counter() - self._start_time) * 1000  # мс
        if self._current_stage not in self.stages:
            self.stages[self._current_stage] = []
        self.stages[self._current_stage].append(elapsed)
        self._current_stage = None

    def get_stats(self) -> dict:
        stats = {}
        for name, times in self.stages.items():
            arr = np.array(times)
            stats[name] = {
                "mean_ms": float(np.mean(arr)),
                "std_ms": float(np.std(arr)),
                "min_ms": float(np.min(arr)),
                "max_ms": float(np.max(arr)),
                "count": len(times),
            }
        return stats


# ============================================================================
# Метрики точности (KITTI: эталон GT)
# ============================================================================

def compute_accuracy_metrics(disparity_est: np.ndarray,
                             disparity_gt: np.ndarray,
                             threshold_px: float = 3.0) -> dict:
    """
    Метрики по эталону KITTI: MAE, RMSE, PC(3px).
    """
    mask = (disparity_gt > 0) & (disparity_est > 0) & np.isfinite(disparity_est)

    if mask.sum() == 0:
        return {"MAE": float("nan"), "RMSE": float("nan"),
                "PC(3px)": float("nan"), "valid_pixels": 0}

    d_est = disparity_est[mask].astype(np.float64)
    d_gt = disparity_gt[mask].astype(np.float64)

    errors = np.abs(d_est - d_gt)
    mae = float(np.mean(errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    pc = float(np.mean(errors < threshold_px) * 100)

    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "PC(3px)": round(pc, 2),
        "valid_pixels": int(mask.sum()),
    }


# ============================================================================
# Безэталонные метрики (общие для KITTI и T265)
# ============================================================================

def compute_density(disparity: np.ndarray) -> float:
    """
    Плотность валидной диспаратности — доля пикселей с положительным
    значением. Для T265 это первичная характеристика покрытия:
    SGBM выдаёт плотную карту, BM — разреженную.
    """
    if disparity.size == 0:
        return 0.0
    valid = (disparity > 0) & np.isfinite(disparity)
    return float(valid.sum() / disparity.size * 100.0)


def compute_lr_consistency(disp_left: np.ndarray, disp_right: np.ndarray,
                           threshold_px: float = 1.0) -> float:
    """
    Левая-правая консистентность: для каждого валидного пикселя x в
    левой карте смотрим |d_R(x - d_L(x))| и считаем долю пикселей с
    | |d_L(x)| - |d_R(x - d_L(x))| | < threshold.

    Заметка о знаках: cv2.ximgproc.createRightMatcher возвращает правую
    диспаратность с отрицательным знаком (это совместимость с WLS-фильтром).
    Поэтому здесь работаем по абсолютным величинам — для метрики
    консистентности нам важна только разница, не направление.

    Эта метрика косвенно характеризует надёжность матчинга — без эталона
    она единственный способ оценить, «согласованы» ли две независимые
    прогонки алгоритма (left→right и right→left).
    """
    h, w = disp_left.shape
    abs_left = np.abs(disp_left)
    abs_right = np.abs(disp_right)

    valid_left = (abs_left > 0) & np.isfinite(disp_left)
    if valid_left.sum() == 0:
        return 0.0

    xs = np.broadcast_to(np.arange(w), (h, w))
    matched_x = (xs - abs_left).astype(np.int32)
    in_bounds = (matched_x >= 0) & (matched_x < w)
    valid = valid_left & in_bounds
    if valid.sum() == 0:
        return 0.0

    ys_grid = np.broadcast_to(np.arange(h).reshape(-1, 1), (h, w))
    mx_clipped = np.clip(matched_x, 0, w - 1)
    sampled = abs_right[ys_grid, mx_clipped]

    valid = valid & (sampled > 0) & np.isfinite(sampled)
    if valid.sum() == 0:
        return 0.0

    diff = np.abs(abs_left - sampled)
    consistent = valid & (diff < threshold_px)
    return float(consistent.sum() / valid.sum() * 100.0)


def compute_smoothness(disparity: np.ndarray) -> float:
    """
    Гладкость карты диспаратности: средняя величина |∇²d| (модуль
    лапласиана) по валидным пикселям. Чем меньше — тем глаже карта.
    Чувствительна к спекл-артефактам BM и «полосатым» артефактам SGM.
    """
    valid = (disparity > 0) & np.isfinite(disparity)
    if valid.sum() == 0:
        return float("nan")
    lap = cv2.Laplacian(disparity.astype(np.float32), cv2.CV_32F, ksize=3)
    return float(np.mean(np.abs(lap[valid])))


def compute_temporal_stability(disparity_stack: np.ndarray) -> dict:
    """
    Темпоральная стабильность: для статичной сцены и неподвижной
    камеры идеальный алгоритм даёт одну и ту же диспаратность во всех
    кадрах. Считаем std по оси времени для каждого пикселя, затем
    усредняем по тем пикселям, где значение валидно во всех кадрах.

    Параметры:
        disparity_stack — массив (T, H, W) из T карт диспаратности

    Возвращает:
        dict с mean_std (средний джиттер диспаратности в пикселях)
        и stable_pixels_pct (% пикселей со std < 1)
    """
    if disparity_stack.shape[0] < 2:
        return {"mean_std_px": float("nan"), "stable_pixels_pct": float("nan")}

    valid = (disparity_stack > 0) & np.isfinite(disparity_stack)
    valid_all_frames = np.all(valid, axis=0)
    if valid_all_frames.sum() == 0:
        return {"mean_std_px": float("nan"), "stable_pixels_pct": 0.0}

    std_map = np.std(disparity_stack, axis=0)
    mean_std = float(std_map[valid_all_frames].mean())
    stable_pct = float((std_map[valid_all_frames] < 1.0).mean() * 100.0)
    return {"mean_std_px": round(mean_std, 4),
            "stable_pixels_pct": round(stable_pct, 2)}


# ============================================================================
# Загрузка данных KITTI
# ============================================================================

def load_kitti_pair(data_dir: str, index: int):
    """
    Стереопара + GT-карта диспаратности из KITTI Stereo 2015.
    """
    idx_str = f"{index:06d}_10.png"
    left_path = os.path.join(data_dir, "image_2", idx_str)
    right_path = os.path.join(data_dir, "image_3", idx_str)
    gt_path = os.path.join(data_dir, "disp_occ_0", idx_str)

    if not os.path.exists(left_path):
        idx_str_alt = f"{index:06d}.png"
        left_path = os.path.join(data_dir, "image_2", idx_str_alt)
        right_path = os.path.join(data_dir, "image_3", idx_str_alt)
        gt_path = os.path.join(data_dir, "disp_occ_0", idx_str_alt)

    if not os.path.exists(left_path):
        return None, None, None

    left = cv2.imread(left_path)
    right = cv2.imread(right_path)

    gt_disp = None
    if os.path.exists(gt_path):
        gt_raw = cv2.imread(gt_path, cv2.IMREAD_UNCHANGED)
        if gt_raw is not None:
            gt_disp = gt_raw.astype(np.float32) / 256.0

    return left, right, gt_disp


def find_available_indices(data_dir: str) -> list:
    indices = []
    img_dir = os.path.join(data_dir, "image_2")
    if not os.path.isdir(img_dir):
        return indices
    for f in sorted(os.listdir(img_dir)):
        if f.endswith(".png"):
            try:
                idx = int(f.split("_")[0])
                indices.append(idx)
            except ValueError:
                pass
    return indices


# ============================================================================
# Загрузка данных T265 (.bag) и ректификация fisheye
# ============================================================================

def _import_pyrealsense2():
    """
    Импорт pyrealsense2 откладывается до момента, когда он реально нужен —
    чтобы режим KITTI работал без установленной librealsense.
    """
    try:
        import pyrealsense2 as rs
        return rs
    except ImportError as e:
        raise RuntimeError(
            "Не установлен pyrealsense2. Поставьте: pip install pyrealsense2==2.40.0.*"
        ) from e


def get_t265_calibration(bag_path: str) -> dict:
    """
    Считывает калибровку T265 из заводских данных, записанных в .bag-файл.

    T265 сохраняет в EEPROM:
      - intrinsics обеих fisheye-камер (модель Калла-Брандта, 4 коэф-та)
      - extrinsics: поворот R и сдвиг T между камерами

    Дополнительная калибровка пользователю не нужна — отдаём её в виде словаря.
    """
    rs = _import_pyrealsense2()
    pipeline = rs.pipeline()
    config = rs.config()
    rs.config.enable_device_from_file(config, bag_path, repeat_playback=False)
    config.enable_stream(rs.stream.fisheye, 1)
    config.enable_stream(rs.stream.fisheye, 2)

    profile = pipeline.start(config)
    try:
        left_stream = profile.get_stream(rs.stream.fisheye, 1).as_video_stream_profile()
        right_stream = profile.get_stream(rs.stream.fisheye, 2).as_video_stream_profile()
        intr_l = left_stream.get_intrinsics()
        intr_r = right_stream.get_intrinsics()
        ext = left_stream.get_extrinsics_to(right_stream)

        K_l = np.array([[intr_l.fx, 0, intr_l.ppx],
                        [0, intr_l.fy, intr_l.ppy],
                        [0, 0, 1]], dtype=np.float64)
        D_l = np.array(intr_l.coeffs[:4], dtype=np.float64).reshape(4, 1)

        K_r = np.array([[intr_r.fx, 0, intr_r.ppx],
                        [0, intr_r.fy, intr_r.ppy],
                        [0, 0, 1]], dtype=np.float64)
        D_r = np.array(intr_r.coeffs[:4], dtype=np.float64).reshape(4, 1)

        R = np.array(ext.rotation, dtype=np.float64).reshape(3, 3)
        T = np.array(ext.translation, dtype=np.float64).reshape(3, 1)

        size = (intr_l.width, intr_l.height)  # (W, H), обычно (848, 800)
        return {"K_l": K_l, "D_l": D_l, "K_r": K_r, "D_r": D_r,
                "R": R, "T": T, "size": size}
    finally:
        pipeline.stop()


def build_rectification_maps(calib: dict, balance: float = 0.0,
                             out_size: tuple = None) -> dict:
    """
    Строит ректификационные отображения для T265 (fisheye → pinhole).

    Параметры:
        balance — 0..1, компромисс между сохранением FOV (1) и отсутствием
                  чёрных областей по краям (0). По опыту 0.0 даёт самую
                  чистую картинку без артефактов на периферии.
        out_size — (W, H) выходного изображения. Если None, берётся
                  половина исходного — это снижает нагрузку без существенной
                  потери информации (T265 fisheye 848x800 → 640x480).
    """
    K_l, D_l = calib["K_l"], calib["D_l"]
    K_r, D_r = calib["K_r"], calib["D_r"]
    R, T = calib["R"], calib["T"]
    size = calib["size"]
    if out_size is None:
        out_size = (640, 480)

    # cv2.fisheye.stereoRectify требует флаг CALIB_ZERO_DISPARITY,
    # чтобы главные точки на ректифицированных картинках совпадали по Y.
    R1, R2, P1, P2, Q = cv2.fisheye.stereoRectify(
        K_l, D_l, K_r, D_r, size, R, T,
        flags=cv2.fisheye.CALIB_ZERO_DISPARITY,
        newImageSize=out_size,
        balance=balance,
        fov_scale=1.0,
    )

    map1_l, map2_l = cv2.fisheye.initUndistortRectifyMap(
        K_l, D_l, R1, P1, out_size, cv2.CV_16SC2)
    map1_r, map2_r = cv2.fisheye.initUndistortRectifyMap(
        K_r, D_r, R2, P2, out_size, cv2.CV_16SC2)

    return {"map1_l": map1_l, "map2_l": map2_l,
            "map1_r": map1_r, "map2_r": map2_r,
            "P1": P1, "P2": P2, "Q": Q,
            "out_size": out_size}


def rectify_pair(left: np.ndarray, right: np.ndarray, maps: dict) -> tuple:
    """Применяет ректификацию к стереопаре fisheye-кадров."""
    rect_l = cv2.remap(left, maps["map1_l"], maps["map2_l"],
                       interpolation=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT)
    rect_r = cv2.remap(right, maps["map1_r"], maps["map2_r"],
                       interpolation=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT)
    return rect_l, rect_r


class T265BagReader:
    """
    Итератор по стереопарам fisheye из .bag-файла T265.

    Использование:
        with T265BagReader("rec.bag") as reader:
            for left, right in reader:
                ...

    Возвращает кадры как одноканальные uint8 numpy-массивы.
    """

    def __init__(self, bag_path: str, max_frames: int = None):
        self.bag_path = bag_path
        self.max_frames = max_frames
        self._rs = None
        self._pipeline = None
        self._frames_read = 0

    def __enter__(self):
        self._rs = _import_pyrealsense2()
        self._pipeline = self._rs.pipeline()
        config = self._rs.config()
        self._rs.config.enable_device_from_file(config, self.bag_path,
                                                repeat_playback=False)
        config.enable_stream(self._rs.stream.fisheye, 1)
        config.enable_stream(self._rs.stream.fisheye, 2)
        profile = self._pipeline.start(config)
        # Отключаем «реальное время» — иначе при тяжёлой обработке кадры
        # будут выкидываться и итерация станет нестабильной.
        playback = profile.get_device().as_playback()
        playback.set_real_time(False)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                pass

    def __iter__(self):
        return self

    def __next__(self):
        if self.max_frames is not None and self._frames_read >= self.max_frames:
            raise StopIteration
        try:
            frames = self._pipeline.wait_for_frames(timeout_ms=5000)
        except RuntimeError:
            # Конец файла или таймаут
            raise StopIteration

        f1 = frames.get_fisheye_frame(1)
        f2 = frames.get_fisheye_frame(2)
        if not f1 or not f2:
            # Пустой кадр — попробуем дальше
            return self.__next__()

        left = np.asanyarray(f1.get_data())
        right = np.asanyarray(f2.get_data())
        self._frames_read += 1
        return left, right


# ============================================================================
# Алгоритмы сопоставления
# ============================================================================

def create_stereo_bm(num_disparities: int = 128, block_size: int = 9) -> cv2.StereoBM:
    stereo = cv2.StereoBM_create(numDisparities=num_disparities,
                                 blockSize=block_size)
    stereo.setPreFilterType(cv2.STEREO_BM_PREFILTER_XSOBEL)
    stereo.setPreFilterSize(9)
    stereo.setPreFilterCap(31)
    stereo.setTextureThreshold(10)
    stereo.setUniquenessRatio(15)
    stereo.setSpeckleWindowSize(100)
    stereo.setSpeckleRange(32)
    return stereo


def create_stereo_sgbm(num_disparities: int = 128, block_size: int = 5,
                       mode: str = "sgbm") -> cv2.StereoSGBM:
    P1 = 8 * 3 * block_size ** 2
    P2 = 32 * 3 * block_size ** 2
    mode_flag = cv2.STEREO_SGBM_MODE_SGBM
    if mode == "hh":
        mode_flag = cv2.STEREO_SGBM_MODE_HH
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=P1, P2=P2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        preFilterCap=63,
        mode=mode_flag,
    )


def create_right_matcher(left_matcher):
    """Правый матчер для WLS-фильтра (требует совместимый объект)."""
    return cv2.ximgproc.createRightMatcher(left_matcher)


def create_wls_filter(left_matcher, lam: float = 8000.0,
                      sigma: float = 1.5):
    """WLS-фильтр (weighted least squares) — требует opencv-contrib."""
    wls = cv2.ximgproc.createDisparityWLSFilter(left_matcher)
    wls.setLambda(lam)
    wls.setSigmaColor(sigma)
    return wls


# ============================================================================
# Постобработка
# ============================================================================

def postprocess_disparity(disparity: np.ndarray,
                          method: str = "none") -> np.ndarray:
    """
    Постобработка карты диспаратности (без WLS — WLS встроен в pipeline).
    """
    if method == "none":
        return disparity
    if method == "median":
        return cv2.medianBlur(disparity.astype(np.float32), 5)
    if method == "bilateral":
        # Билатерал работает с uint8 — нормализуем, фильтруем, восстанавливаем
        disp_max = float(disparity.max()) if disparity.max() > 0 else 1.0
        disp_norm = np.clip(disparity / disp_max * 255.0, 0, 255).astype(np.uint8)
        disp_filtered = cv2.bilateralFilter(disp_norm, 9, 75, 75)
        return disp_filtered.astype(np.float32) * (disp_max / 255.0)
    return disparity


# ============================================================================
# Конвейер обработки одной стереопары
# ============================================================================

def process_stereo_pair(left: np.ndarray, right: np.ndarray,
                        stereo_matcher, timer: StageTimer,
                        postprocess: str = "median") -> np.ndarray:
    """
    Один проход «production»-конвейера: только левая диспаратность.
    Все этапы замеряются таймером; именно эта функция определяет T_mean/FPS.

    Возвращает карту диспаратности (float32, в пикселях).
    """
    # Этап 1: преобразование в серый
    timer.start("grayscale")
    if left.ndim == 3:
        left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    else:
        left_gray, right_gray = left, right
    timer.stop()

    # Этап 2: сопоставление
    timer.start("matching")
    disparity_raw = stereo_matcher.compute(left_gray, right_gray)
    timer.stop()

    # Этап 3: нормализация (OpenCV выдаёт int16, значения × 16)
    timer.start("normalization")
    disparity = disparity_raw.astype(np.float32) / 16.0
    disparity[disparity < 0] = 0
    timer.stop()

    # Этап 4: постобработка
    timer.start("postprocessing")
    disparity = postprocess_disparity(disparity, method=postprocess)
    timer.stop()

    return disparity


def process_stereo_pair_wls(left: np.ndarray, right: np.ndarray,
                            stereo_matcher, right_matcher, wls_filter,
                            timer: StageTimer) -> np.ndarray:
    """
    Конвейер с WLS-постобработкой. WLS требует одновременно левую и
    правую карты диспаратности — поэтому правый матчер здесь часть
    «production»-пути и его время попадает в T_mean.
    """
    timer.start("grayscale")
    if left.ndim == 3:
        left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        guide = left
    else:
        left_gray, right_gray = left, right
        guide = cv2.cvtColor(left_gray, cv2.COLOR_GRAY2BGR)
    timer.stop()

    timer.start("matching")
    disparity_raw_l = stereo_matcher.compute(left_gray, right_gray)
    disparity_raw_r = right_matcher.compute(right_gray, left_gray)
    timer.stop()

    timer.start("normalization")
    # WLS принимает int16 как есть
    timer.stop()

    timer.start("postprocessing")
    disp_filtered = wls_filter.filter(disparity_raw_l, guide,
                                      disparity_map_right=disparity_raw_r)
    disparity = disp_filtered.astype(np.float32) / 16.0
    disparity[disparity < 0] = 0
    timer.stop()

    return disparity


def compute_right_disparity_for_lr(stereo_matcher,
                                    left_gray: np.ndarray,
                                    right_gray: np.ndarray) -> np.ndarray:
    """
    Считает правую карту диспаратности для LR-проверки.
    Не входит в основной таймер (это «evaluation», а не «production»).

    Алгоритм:
      1. Пробуем cv2.ximgproc.createRightMatcher — это родной путь
         OpenCV; в свежих opencv-contrib-python он иногда не биндится
         в Python (известная регрессия).
      2. Fallback: переворачиваем оба изображения по горизонтали,
         прогоняем тот же матчер, переворачиваем результат обратно.
         Это эквивалентно «правой проходке» и работает в любой
         версии OpenCV без зависимостей от ximgproc.

    Возвращает float32 (значения уже / 16).
    """
    try:
        right_matcher = cv2.ximgproc.createRightMatcher(stereo_matcher)
        disp_raw = right_matcher.compute(right_gray, left_gray)
    except (AttributeError, cv2.error):
        # Flip-based fallback — портативный и не зависит от ximgproc
        lf = cv2.flip(left_gray, 1)
        rf = cv2.flip(right_gray, 1)
        disp_raw_flipped = stereo_matcher.compute(rf, lf)
        disp_raw = cv2.flip(disp_raw_flipped, 1)

    return disp_raw.astype(np.float32) / 16.0


# ============================================================================
# Визуализация
# ============================================================================

def colorize_disparity(disparity: np.ndarray, max_disp: float = None) -> np.ndarray:
    if max_disp is None:
        valid = disparity[disparity > 0]
        max_disp = float(np.percentile(valid, 95)) if valid.size > 0 else 1.0
    disp_norm = np.clip(disparity / max_disp * 255, 0, 255).astype(np.uint8)
    disp_color = cv2.applyColorMap(disp_norm, cv2.COLORMAP_MAGMA)
    disp_color[disparity <= 0] = [0, 0, 0]
    return disp_color


def create_comparison_image(left: np.ndarray,
                            results: dict,
                            gt_disp: np.ndarray = None) -> np.ndarray:
    h, w = left.shape[:2]
    target_w = 600
    scale = target_w / w
    target_h = int(h * scale)

    panels = []

    if left.ndim == 2:
        left_show = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
    else:
        left_show = left
    left_resized = cv2.resize(left_show, (target_w, target_h))
    cv2.putText(left_resized, "Input (Left)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    panels.append(left_resized)

    if gt_disp is not None:
        gt_color = colorize_disparity(gt_disp)
        gt_resized = cv2.resize(gt_color, (target_w, target_h))
        cv2.putText(gt_resized, "Ground Truth", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        panels.append(gt_resized)

    for name, data in results.items():
        disp_color = colorize_disparity(data["disparity"])
        disp_resized = cv2.resize(disp_color, (target_w, target_h))

        label = name
        if "metrics" in data and "MAE" in data["metrics"]:
            m = data["metrics"]
            if not np.isnan(m["MAE"]):
                label += f" | MAE={m['MAE']:.2f}"
        if "fps" in data:
            label += f" | {data['fps']:.1f} fps"

        cv2.putText(disp_resized, label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        panels.append(disp_resized)

    rows = []
    for i in range(0, len(panels), 2):
        if i + 1 < len(panels):
            rows.append(np.hstack([panels[i], panels[i + 1]]))
        else:
            pad = np.zeros_like(panels[i])
            rows.append(np.hstack([panels[i], pad]))
    return np.vstack(rows)


# ============================================================================
# Конфигурации алгоритмов (общие для KITTI и T265)
# ============================================================================

class _FlipRightMatcher:
    """
    Обёртка-«правый матчер» через горизонтальный flip — заменяет
    cv2.ximgproc.createRightMatcher в окружениях, где он не биндится.
    Имеет тот же интерфейс .compute(rightGray, leftGray) → int16 disparity.
    """
    def __init__(self, left_matcher):
        self._matcher = left_matcher

    def compute(self, right_gray, left_gray):
        # createRightMatcher возвращает диспаратность с отрицательным
        # знаком (это совместимость с WLS-фильтром). Воспроизводим этот
        # знак, чтобы WLS принимал результат корректно.
        rf = cv2.flip(right_gray, 1)
        lf = cv2.flip(left_gray, 1)
        # Здесь правое (flipped) играет роль «левого», левое — «правого»
        disp_flipped = self._matcher.compute(rf, lf)
        disp_unflipped = cv2.flip(disp_flipped, 1)
        return -disp_unflipped


def build_algorithms(num_disparities: int = 128, with_wls: bool = True) -> dict:
    """
    Девять конфигураций для эксперимента. Семь — те же, что и в исходной
    работе. Восьмая и девятая (BM+WLS, SGBM+WLS) добавлены, чтобы расширить
    Парето-фронт: WLS обычно даёт большой прирост плотности и точности
    при умеренном росте времени.
    """
    bm_9 = create_stereo_bm(num_disparities, block_size=9)
    bm_15 = create_stereo_bm(num_disparities, block_size=15)
    sgbm_8_5 = create_stereo_sgbm(num_disparities, block_size=5, mode="sgbm")
    sgbm_8_3 = create_stereo_sgbm(num_disparities, block_size=3, mode="sgbm")
    sgbm_hh = create_stereo_sgbm(num_disparities, block_size=5, mode="hh")
    sgbm_8_5_b = create_stereo_sgbm(num_disparities, block_size=5, mode="sgbm")
    sgbm_8_5_n = create_stereo_sgbm(num_disparities, block_size=5, mode="sgbm")

    algorithms = {
        "BM (block=9)":            {"matcher": bm_9,      "postprocess": "median",    "wls": False},
        "BM (block=15)":           {"matcher": bm_15,     "postprocess": "median",    "wls": False},
        "SGBM-8dir (block=5)":     {"matcher": sgbm_8_5,  "postprocess": "median",    "wls": False},
        "SGBM-8dir (block=3)":     {"matcher": sgbm_8_3,  "postprocess": "median",    "wls": False},
        "SGBM-HH (block=5)":       {"matcher": sgbm_hh,   "postprocess": "median",    "wls": False},
        "SGBM-8dir + bilateral":   {"matcher": sgbm_8_5_b,"postprocess": "bilateral", "wls": False},
        "SGBM-8dir (no postproc)": {"matcher": sgbm_8_5_n,"postprocess": "none",      "wls": False},
    }
    if with_wls:
        # WLS требует cv2.ximgproc.createDisparityWLSFilter. createRightMatcher
        # может быть недоступен в текущей сборке opencv-contrib-python — в этом
        # случае подставляем _FlipRightMatcher (тот же эффект через flip).
        try:
            bm_wls = create_stereo_bm(num_disparities, block_size=9)
            sgbm_wls = create_stereo_sgbm(num_disparities, block_size=5, mode="sgbm")

            try:
                bm_rm = cv2.ximgproc.createRightMatcher(bm_wls)
                sgbm_rm = cv2.ximgproc.createRightMatcher(sgbm_wls)
                rm_source = "ximgproc"
            except (AttributeError, cv2.error):
                bm_rm = _FlipRightMatcher(bm_wls)
                sgbm_rm = _FlipRightMatcher(sgbm_wls)
                rm_source = "flip-fallback"

            bm_wls_filter = create_wls_filter(bm_wls)
            sgbm_wls_filter = create_wls_filter(sgbm_wls)

            algorithms["BM + WLS"] = {
                "matcher": bm_wls,
                "right_matcher": bm_rm,
                "wls_filter": bm_wls_filter,
                "postprocess": None, "wls": True,
            }
            algorithms["SGBM-8dir + WLS"] = {
                "matcher": sgbm_wls,
                "right_matcher": sgbm_rm,
                "wls_filter": sgbm_wls_filter,
                "postprocess": None, "wls": True,
            }
            print(f"[i] WLS включён (правый матчер: {rm_source})")
        except (AttributeError, cv2.error) as e:
            print(f"[!] WLS недоступен (нужен opencv-contrib-python): {e}")
    return algorithms


# ============================================================================
# Эксперимент: KITTI
# ============================================================================

def run_experiment_kitti(data_dir: str, output_dir: str,
                         num_images: int = 20,
                         num_disparities: int = 128,
                         with_lr: bool = True):
    """
    Эксперимент на KITTI Stereo 2015 с эталонными картами диспаратности.

    Метрики:
        точность — MAE, RMSE, PC(3px) (по GT)
        безэталонные — плотность, LR-консистентность, гладкость
        производительность — T_mean, T_std, FPS, разбивка по этапам
    """
    os.makedirs(output_dir, exist_ok=True)

    indices = find_available_indices(data_dir)
    if not indices:
        print(f"[ОШИБКА] Не найдены изображения в {data_dir}/image_2/")
        print("Структура: data_dir/image_2/000000_10.png, image_3/..., disp_occ_0/...")
        return None

    indices = indices[:num_images]
    print(f"KITTI: найдено {len(indices)} изображений, обрабатываем.\n")

    algorithms = build_algorithms(num_disparities, with_wls=True)

    all_results = {name: {"timers": StageTimer(), "accuracy": [],
                          "density": [], "lr": [], "smoothness": [],
                          "total_times": []} for name in algorithms}

    for img_idx, kitti_idx in enumerate(indices):
        left, right, gt_disp = load_kitti_pair(data_dir, kitti_idx)
        if left is None:
            print(f"  [!] Пропуск {kitti_idx}: файл не найден")
            continue

        print(f"[{img_idx + 1}/{len(indices)}] KITTI {kitti_idx:06d} "
              f"({left.shape[1]}x{left.shape[0]})...")

        # Серые версии — для расчёта LR-консистентности (вне таймера)
        left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

        for alg_name, cfg in algorithms.items():
            timer = all_results[alg_name]["timers"]
            t_start = time.perf_counter()

            if cfg.get("wls"):
                disparity = process_stereo_pair_wls(
                    left, right, cfg["matcher"],
                    cfg["right_matcher"], cfg["wls_filter"], timer)
            else:
                disparity = process_stereo_pair(
                    left, right, cfg["matcher"], timer,
                    postprocess=cfg["postprocess"])

            t_total = (time.perf_counter() - t_start) * 1000
            all_results[alg_name]["total_times"].append(t_total)

            # ---- метрики (вне таймера, чтобы не раздувать T_mean) ----
            if gt_disp is not None:
                all_results[alg_name]["accuracy"].append(
                    compute_accuracy_metrics(disparity, gt_disp, threshold_px=3.0))
            all_results[alg_name]["density"].append(compute_density(disparity))
            all_results[alg_name]["smoothness"].append(compute_smoothness(disparity))

            # LR-консистентность — для не-WLS конфигураций (для WLS LR-чек
            # уже выполнен внутри фильтра и отражается на плотности).
            if with_lr and not cfg.get("wls"):
                disp_r = compute_right_disparity_for_lr(
                    cfg["matcher"], left_gray, right_gray)
                all_results[alg_name]["lr"].append(
                    compute_lr_consistency(disparity, disp_r, threshold_px=1.0))

            if img_idx == 0:
                all_results[alg_name]["sample_disparity"] = disparity.copy()

        if img_idx == 0:
            sample_results = {}
            for alg_name in algorithms:
                sample_results[alg_name] = {
                    "disparity": all_results[alg_name]["sample_disparity"]}
                if all_results[alg_name]["accuracy"]:
                    sample_results[alg_name]["metrics"] = all_results[alg_name]["accuracy"][0]
            comp = create_comparison_image(left, sample_results, gt_disp)
            cv2.imwrite(os.path.join(output_dir, "comparison.png"), comp)
            print(f"  Сохранено: {output_dir}/comparison.png")

    return _finalize_report(all_results, algorithms, output_dir,
                            mode="kitti", num_disparities=num_disparities)


# ============================================================================
# Эксперимент: T265
# ============================================================================

def run_experiment_t265(bag_path: str, output_dir: str,
                        num_frames: int = 60,
                        num_disparities: int = 128,
                        rect_size: tuple = (640, 480),
                        rect_balance: float = 0.0,
                        static_window: tuple = None):
    """
    Эксперимент на записи Intel RealSense T265.

    Параметры:
        num_frames    — сколько кадров обработать (берутся первые)
        rect_size     — (W, H) изображения после ректификации; по умолч. 640x480
        rect_balance  — параметр balance для cv2.fisheye.stereoRectify (0..1)
        static_window — (start, end) индексы кадров со статичной сценой
                        для расчёта темпоральной стабильности; если None,
                        берутся первые 30 кадров

    Метрики:
        безэталонные — плотность, LR-консистентность, гладкость, темп. стабильность
        производительность — T_mean, T_std, FPS, разбивка по этапам
    """
    os.makedirs(output_dir, exist_ok=True)

    print(f"T265: чтение калибровки из {bag_path}...")
    calib = get_t265_calibration(bag_path)
    print(f"  Размер кадра:    {calib['size']}")
    print(f"  Базовая длина:   {np.linalg.norm(calib['T']) * 1000:.2f} мм")
    print(f"  Размер выхода:   {rect_size}")

    maps = build_rectification_maps(calib, balance=rect_balance,
                                    out_size=rect_size)

    # Сохраняем калибровку и Q-матрицу для воспроизводимости
    np.savez(os.path.join(output_dir, "calibration.npz"),
             K_l=calib["K_l"], D_l=calib["D_l"],
             K_r=calib["K_r"], D_r=calib["D_r"],
             R=calib["R"], T=calib["T"],
             P1=maps["P1"], P2=maps["P2"], Q=maps["Q"])

    if static_window is None:
        static_window = (0, min(30, num_frames))

    algorithms = build_algorithms(num_disparities, with_wls=True)
    all_results = {name: {"timers": StageTimer(), "density": [], "lr": [],
                          "smoothness": [], "total_times": [],
                          "static_disps": []} for name in algorithms}

    print(f"T265: обработка {num_frames} кадров...")
    with T265BagReader(bag_path, max_frames=num_frames) as reader:
        for frame_idx, (left_raw, right_raw) in enumerate(reader):

            # Ректификация — один раз на кадр, не зависит от алгоритма
            t_rect_start = time.perf_counter()
            left, right = rectify_pair(left_raw, right_raw, maps)
            rect_ms = (time.perf_counter() - t_rect_start) * 1000

            if frame_idx % 10 == 0:
                print(f"  кадр {frame_idx}/{num_frames}  "
                      f"(ректификация {rect_ms:.1f} мс)")

            # Для LR-консистентности (вне основного таймера)
            left_gray_for_lr = left if left.ndim == 2 else cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            right_gray_for_lr = right if right.ndim == 2 else cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

            for alg_name, cfg in algorithms.items():
                timer = all_results[alg_name]["timers"]
                # Учитываем ректификацию в общем времени — это часть конвейера T265
                timer.stages.setdefault("rectification", []).append(rect_ms)

                t_start = time.perf_counter()
                if cfg.get("wls"):
                    disparity = process_stereo_pair_wls(
                        left, right, cfg["matcher"],
                        cfg["right_matcher"], cfg["wls_filter"], timer)
                else:
                    disparity = process_stereo_pair(
                        left, right, cfg["matcher"], timer,
                        postprocess=cfg["postprocess"])
                t_total = (time.perf_counter() - t_start) * 1000 + rect_ms

                all_results[alg_name]["total_times"].append(t_total)
                all_results[alg_name]["density"].append(compute_density(disparity))
                all_results[alg_name]["smoothness"].append(compute_smoothness(disparity))

                # LR — отдельно от таймера, для не-WLS конфигураций
                if not cfg.get("wls"):
                    disp_r = compute_right_disparity_for_lr(
                        cfg["matcher"], left_gray_for_lr, right_gray_for_lr)
                    all_results[alg_name]["lr"].append(
                        compute_lr_consistency(disparity, disp_r, threshold_px=1.0))

                # Сохраняем кадры внутри статического окна для темп. стабильности
                if static_window[0] <= frame_idx < static_window[1]:
                    all_results[alg_name]["static_disps"].append(disparity.copy())

                if frame_idx == 45:
                    all_results[alg_name]["sample_disparity"] = disparity.copy()
                    all_results[alg_name]["sample_left"] = left.copy()

            if frame_idx == 45:
                sample_results = {alg: {"disparity": all_results[alg]["sample_disparity"]}
                                  for alg in algorithms}
                comp = create_comparison_image(left, sample_results, gt_disp=None)
                cv2.imwrite(os.path.join(output_dir, "comparison.png"), comp)
                cv2.imwrite(os.path.join(output_dir, "left_rectified.png"), left)
                cv2.imwrite(os.path.join(output_dir, "right_rectified.png"), right)
                print(f"  Сохранено: {output_dir}/comparison.png, *_rectified.png")

    # Темпоральная стабильность по статичному окну
    for alg_name in algorithms:
        stack = all_results[alg_name]["static_disps"]
        if len(stack) >= 2:
            arr = np.stack(stack, axis=0)
            all_results[alg_name]["temporal"] = compute_temporal_stability(arr)
        else:
            all_results[alg_name]["temporal"] = {"mean_std_px": float("nan"),
                                                 "stable_pixels_pct": float("nan")}

    return _finalize_report(all_results, algorithms, output_dir,
                            mode="t265", num_disparities=num_disparities)


# ============================================================================
# Формирование отчёта
# ============================================================================

def _safe_mean(lst):
    arr = np.array([x for x in lst if x is not None and not (isinstance(x, float) and np.isnan(x))])
    return float(arr.mean()) if arr.size > 0 else float("nan")


def _finalize_report(all_results, algorithms, output_dir,
                     mode: str, num_disparities: int):
    print("\n" + "=" * 110)
    print(f"РЕЗУЛЬТАТЫ ЭКСПЕРИМЕНТА ({mode.upper()})")
    print("=" * 110)

    # Заголовок таблицы
    if mode == "kitti":
        header = (f"{'Алгоритм':<28} {'MAE':>6} {'RMSE':>6} {'PC3':>6} "
                  f"{'Dens':>6} {'LR':>6} {'Smth':>6} "
                  f"{'T_ms':>7} {'std':>6} {'FPS':>5}")
    else:
        header = (f"{'Алгоритм':<28} {'Dens':>6} {'LR':>6} {'Smth':>6} "
                  f"{'TStd':>6} {'TStab%':>7} "
                  f"{'T_ms':>7} {'std':>6} {'FPS':>5}")
    print(header)
    print("-" * len(header))

    report = {"mode": mode, "num_disparities": num_disparities, "results": {}}

    for alg_name in algorithms:
        d = all_results[alg_name]
        times = np.array(d["total_times"]) if d["total_times"] else np.array([0])
        t_mean = float(np.mean(times))
        t_std = float(np.std(times))
        fps = 1000.0 / t_mean if t_mean > 0 else 0.0

        density = _safe_mean(d["density"])
        lr = _safe_mean(d["lr"]) if d["lr"] else float("nan")
        smoothness = _safe_mean(d["smoothness"])

        entry = {
            "performance": {"mean_ms": round(t_mean, 2),
                            "std_ms": round(t_std, 2),
                            "fps": round(fps, 1)},
            "density_pct": round(density, 2),
            "lr_consistency_pct": round(lr, 2) if not np.isnan(lr) else None,
            "smoothness": round(smoothness, 4),
            "stages": d["timers"].get_stats(),
        }

        if mode == "kitti":
            acc = d["accuracy"]
            mae = _safe_mean([m["MAE"] for m in acc])
            rmse = _safe_mean([m["RMSE"] for m in acc])
            pc = _safe_mean([m.get("PC(3px)", float("nan")) for m in acc])
            entry["accuracy"] = {"MAE": round(mae, 4),
                                 "RMSE": round(rmse, 4),
                                 "PC(3px)": round(pc, 2)}
            lr_str = f"{lr:>5.1f}%" if not np.isnan(lr) else f"{'—':>6}"
            row = (f"{alg_name:<28} {mae:>6.2f} {rmse:>6.2f} {pc:>6.1f} "
                   f"{density:>5.1f}% {lr_str} {smoothness:>6.2f} "
                   f"{t_mean:>6.1f}ms {t_std:>5.1f} {fps:>5.1f}")
        else:
            temp = d.get("temporal", {})
            tstd = temp.get("mean_std_px", float("nan"))
            tstab = temp.get("stable_pixels_pct", float("nan"))
            entry["temporal"] = {"mean_std_px": tstd, "stable_pixels_pct": tstab}
            lr_str = f"{lr:>5.1f}%" if not np.isnan(lr) else f"{'—':>6}"
            tstd_str = f"{tstd:>6.2f}" if not np.isnan(tstd) else f"{'—':>6}"
            tstab_str = f"{tstab:>5.1f}%" if not np.isnan(tstab) else f"{'—':>6}"
            row = (f"{alg_name:<28} {density:>5.1f}% {lr_str} {smoothness:>6.2f} "
                   f"{tstd_str} {tstab_str} "
                   f"{t_mean:>6.1f}ms {t_std:>5.1f} {fps:>5.1f}")
        print(row)
        report["results"][alg_name] = entry

    print("-" * len(header))

    # Разбивка по этапам для опорного алгоритма
    print("\nРазбивка по этапам конвейера (SGBM-8dir, block=5):")
    print("-" * 60)
    sgbm_key = "SGBM-8dir (block=5)"
    if sgbm_key in report["results"]:
        stages = report["results"][sgbm_key]["stages"]
        total_stage_time = sum(s["mean_ms"] for s in stages.values())
        for stage_name, stats in stages.items():
            pct = stats["mean_ms"] / total_stage_time * 100 if total_stage_time > 0 else 0
            print(f"  {stage_name:<20} {stats['mean_ms']:>7.2f} ms "
                  f"(±{stats['std_ms']:.2f})  [{pct:.1f}%]")
        print(f"  {'ИТОГО':<20} {total_stage_time:>7.2f} ms")

    report_path = os.path.join(output_dir, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nПолный отчёт: {report_path}")

    # Сохраняем отдельные карты диспаратности для первого кадра
    for alg_name in algorithms:
        if "sample_disparity" in all_results[alg_name]:
            disp = all_results[alg_name]["sample_disparity"]
            disp_color = colorize_disparity(disp)
            safe_name = (alg_name.replace(" ", "_").replace("(", "")
                                  .replace(")", "").replace("+", "_")
                                  .replace("=", ""))
            cv2.imwrite(os.path.join(output_dir, f"disp_{safe_name}.png"), disp_color)

    print(f"Карты диспаратности: {output_dir}/disp_*.png")
    return report


# ============================================================================
# Точка входа
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Конвейер обработки стереоизображений (KITTI / T265)")
    parser.add_argument("--mode", type=str, choices=["kitti", "t265"],
                        default="kitti",
                        help="Режим: kitti (датасет) или t265 (запись с камеры)")
    parser.add_argument("--output_dir", type=str, default="./results",
                        help="Директория для результатов")
    parser.add_argument("--num_disparities", type=int, default=128,
                        help="Диапазон поиска диспаратности (кратно 16)")

    # KITTI
    parser.add_argument("--data_dir", type=str, default="./kitti_stereo/training",
                        help="[kitti] Путь к KITTI (image_2/, image_3/, disp_occ_0/)")
    parser.add_argument("--num_images", type=int, default=20,
                        help="[kitti] Сколько изображений обработать")

    # T265
    parser.add_argument("--bag", type=str, default=None,
                        help="[t265] Путь к .bag-файлу")
    parser.add_argument("--num_frames", type=int, default=60,
                        help="[t265] Сколько кадров обработать")
    parser.add_argument("--rect_w", type=int, default=640,
                        help="[t265] Ширина после ректификации")
    parser.add_argument("--rect_h", type=int, default=480,
                        help="[t265] Высота после ректификации")
    parser.add_argument("--rect_balance", type=float, default=0.0,
                        help="[t265] balance для stereoRectify (0..1)")
    parser.add_argument("--static_start", type=int, default=0,
                        help="[t265] Начало статичного окна (для темп. стабильности)")
    parser.add_argument("--static_end", type=int, default=30,
                        help="[t265] Конец статичного окна")

    args = parser.parse_args()

    print("=" * 60)
    print("Конвейер обработки стереоизображений — ВКР Бугров Е.П.")
    print("=" * 60)
    print(f"Режим:              {args.mode}")
    print(f"Результаты:         {args.output_dir}")
    print(f"OpenCV:             {cv2.__version__}")
    print(f"ximgproc (WLS):     {'да' if hasattr(cv2, 'ximgproc') else 'НЕТ'}")
    print(f"Диапазон дисп.:     {args.num_disparities}")
    print("=" * 60 + "\n")

    if args.mode == "kitti":
        print(f"Датасет:            {args.data_dir}")
        print(f"Кол-во изображений: {args.num_images}\n")
        run_experiment_kitti(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            num_images=args.num_images,
            num_disparities=args.num_disparities,
        )
    else:
        if not args.bag:
            parser.error("--bag обязателен для режима t265")
        if not os.path.exists(args.bag):
            parser.error(f"Файл не найден: {args.bag}")
        print(f"Bag-файл:           {args.bag}")
        print(f"Кол-во кадров:      {args.num_frames}")
        print(f"Ректификация:       {args.rect_w}x{args.rect_h} "
              f"(balance={args.rect_balance})")
        print(f"Статичное окно:     {args.static_start}..{args.static_end}\n")
        run_experiment_t265(
            bag_path=args.bag,
            output_dir=args.output_dir,
            num_frames=args.num_frames,
            num_disparities=args.num_disparities,
            rect_size=(args.rect_w, args.rect_h),
            rect_balance=args.rect_balance,
            static_window=(args.static_start, args.static_end),
        )


if __name__ == "__main__":
    main()