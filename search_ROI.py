import pyautogui
import time

print("Программа для определения координат мыши.")
print("Переместите курсор в нужную точку и не двигайте 3 секунды.")
print("Нажмите Ctrl+C в консоли, чтобы выйти.")

try:
    while True:
        x, y = pyautogui.position()
        position_str = f"X: {str(x).rjust(4)} Y: {str(y).rjust(4)}"
        print(position_str, end='\r')
        time.sleep(1)
except KeyboardInterrupt:
    print("\nГотово.")