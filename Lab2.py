import time
import wave

import matplotlib.pyplot as plt
import numpy as np


def read_wav_file(file_name):
    """Читает WAV-файл и возвращает частоту дискретизации и отсчёты."""
    with wave.open(file_name, "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        frame_rate = wav_file.getframerate()
        frames_count = wav_file.getnframes()

        raw_data = wav_file.readframes(frames_count)

    if sample_width == 1:
        dtype = np.uint8
    elif sample_width == 2:
        dtype = np.int16
    elif sample_width == 4:
        dtype = np.int32
    else:
        raise ValueError("Неподдерживаемая разрядность WAV-файла.")

    samples = np.frombuffer(raw_data, dtype=dtype)

    # Если файл стерео, берём только первый канал.
    if channels > 1:
        samples = samples.reshape(-1, channels)
        samples = samples[:, 0]

    # Для 8-битного звука смещаем значения к нулю.
    if sample_width == 1:
        samples = samples.astype(np.int16) - 128

    return frame_rate, samples


def get_samples_count(max_count):
    """Получает количество отсчётов от пользователя."""
    while True:
        try:
            count = int(input("Введите количество отсчётов для графика: "))

            if count <= 0:
                print("Количество отсчётов должно быть больше нуля.")
                continue

            if count > max_count:
                print("В файле меньше отсчётов. Будут использованы все отсчёты.")
                return max_count

            return count

        except ValueError:
            print("Ошибка: необходимо ввести целое число.")


def plot_samples(samples):
    """Строит линейный сплошной график отсчётов сигнала."""
    sample_numbers = np.arange(len(samples))

    plt.figure()
    plt.plot(sample_numbers, samples, linestyle="-")
    plt.title("Линейный график дискретных отсчётов сигнала")
    plt.xlabel("Номер отсчёта")
    plt.ylabel("Амплитуда, усл. ед.")
    plt.grid(True)
    plt.show()


def plot_oscillogram(samples, frame_rate):
    """Строит осциллограмму звукового сигнала."""
    time_axis = np.arange(len(samples)) / frame_rate

    plt.figure()
    plt.plot(time_axis, samples, linestyle="-")
    plt.title("Осциллограмма звукового сигнала")
    plt.xlabel("Время, с")
    plt.ylabel("Амплитуда, усл. ед.")
    plt.grid(True)
    plt.show()


def plot_cepstrum(samples, frame_rate):
    """Строит кепстр: ОДПФ[ln(Re² + Im²)]."""
    spectrum = np.fft.fft(samples)

    real_part = spectrum.real
    imag_part = spectrum.imag

    log_power_spectrum = np.log(real_part ** 2 + imag_part ** 2 + 1)
    cepstrum = np.fft.ifft(log_power_spectrum).real

    quefrency_axis = np.arange(len(cepstrum)) / frame_rate

    plt.figure()
    plt.plot(quefrency_axis, cepstrum, linestyle="-")
    plt.title("Кепстр звукового сигнала: ОДПФ[ln(Re² + Im²)]")
    plt.xlabel("Кефренция, с")
    plt.ylabel("Амплитуда кепстра, усл. ед.")
    plt.grid(True)
    plt.show()


def plot_histogram(samples):
    """Строит гистограмму отсчётов сигнала."""
    plt.figure()
    plt.hist(samples, bins=50)
    plt.title("Гистограмма отсчётов звукового сигнала")
    plt.xlabel("Амплитуда, усл. ед.")
    plt.ylabel("Количество отсчётов")
    plt.grid(True)
    plt.show()


def main():
    """Основная функция программы."""
    start_time = time.time()

    file_name = input("Введите имя WAV-файла: ")

    try:
        frame_rate, samples = read_wav_file(file_name)

        print("\nИнформация о WAV-файле:")
        print(f"Частота дискретизации: {frame_rate} Гц")
        print(f"Общее количество отсчётов: {len(samples)}")

        if frame_rate != 8000:
            print("Внимание: частота файла отличается от 8000 Гц.")

        count = get_samples_count(len(samples))
        selected_samples = samples[:count]

        plot_samples(selected_samples)
        plot_oscillogram(samples, frame_rate)
        plot_cepstrum(samples, frame_rate)
        plot_histogram(samples)

    except FileNotFoundError:
        print("Ошибка: WAV-файл не найден.")
    except wave.Error:
        print("Ошибка: выбранный файл не является корректным WAV-файлом.")
    except ValueError as error:
        print(f"Ошибка: {error}")
    except Exception as error:
        print(f"Непредвиденная ошибка: {error}")

    print(f"\nВремя выполнения программы: {time.time() - start_time:.4f} seconds")


main()