import platform, sys, cv2, numpy
import psutil  # pip install psutil если не установлен

print("ОС:", platform.system(), platform.release(), platform.version())
print("Процессор:", platform.processor())
print("Архитектура:", platform.machine())
print("Ядер физических:", psutil.cpu_count(logical=False))
print("Потоков логических:", psutil.cpu_count(logical=True))
print("Частота CPU (МГц):", psutil.cpu_freq().max if psutil.cpu_freq() else "н/д")
print("ОЗУ всего (ГБ):", round(psutil.virtual_memory().total / 1024**3, 1))
print("Python:", sys.version.split()[0])
print("OpenCV:", cv2.__version__)
print("NumPy:", numpy.__version__)
print("CUDA доступна в OpenCV:", cv2.cuda.getCudaEnabledDeviceCount() > 0
      if hasattr(cv2, 'cuda') else False)