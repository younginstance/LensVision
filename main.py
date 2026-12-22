from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from PIL import Image
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W


FORMATS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
FILE_FILTER = "Снимки (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)"
COLORS = {
    "Царапина": "#ff6174",
    "Трещина": "#ffa565",
    "Пузырёк": "#72d3ff",
    "Включение": "#bf9cff",
    "Скол": "#f8d46b",
    "Загрязнение": "#69db9e",
    "Неоднородность": "#ff9ac7",
    "Возможный дефект покрытия": "#65dfd4",
    "Неопределённый дефект": "#b6c3d1",
}
NOTE = (
    "Типы дефектов предварительные. Размеры относятся к проекции на снимке. "
    "Допуски задаёт пользователь."
)


@dataclass
class Defect:
    kind: str
    x: float
    y: float
    length: float
    width: float
    area: int
    perimeter: float
    diameter: float
    angle: float
    contrast: float
    box: tuple[int, int, int, int]
    mask: np.ndarray

    def values(self, scale: float) -> list:
        return [
            self.kind, self.x, self.y, self.length * scale, self.width * scale,
            self.area * scale**2, self.perimeter * scale, self.diameter * scale,
            self.angle, self.contrast,
        ]


@dataclass
class Result:
    roi: np.ndarray
    expected: np.ndarray
    processed: np.ndarray
    contrast: np.ndarray
    edges: np.ndarray
    defects: list[Defect]
    trusted_roi: bool

    def mask(self) -> np.ndarray:
        union = np.zeros_like(self.roi)
        for obj in self.defects:
            x, y, w, h = obj.box
            dst = union[y:y+h, x:x+w]
            cv.bitwise_or(dst, obj.mask, dst=dst)
        return union

    def damage(self) -> float:
        return 100 * cv.countNonZero(self.mask()) / max(1, cv.countNonZero(self.expected))


def load_photo(path: str | Path) -> np.ndarray:
    with Image.open(path) as file:
        operation = file.getexif().get(274, 1)
    image = cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_UNCHANGED)
    if image is None or min(image.shape[:2]) < 32 or image.dtype not in (np.uint8, np.uint16):
        raise ValueError("Нужен корректный 8- или 16-битный снимок размером от 32 × 32.")
    operations = {
        2: lambda a: cv.flip(a, 1),
        3: lambda a: cv.flip(a, -1),
        4: lambda a: cv.flip(a, 0),
        5: cv.transpose,
        6: lambda a: cv.rotate(a, cv.ROTATE_90_CLOCKWISE),
        7: lambda a: cv.flip(cv.transpose(a), -1),
        8: lambda a: cv.rotate(a, cv.ROTATE_90_COUNTERCLOCKWISE),
    }
    if operation in operations:
        image = operations[operation](image)
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv.cvtColor(image, cv.COLOR_BGRA2BGR)
    return image


def tone(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    lo, hi = np.percentile(image[::5, ::5], [0.2, 99.9])
    lut = np.clip(
        (np.arange(65536) - lo) * 255 / max(32, hi - lo), 0, 255
    ).astype(np.uint8)
    return lut[image]


def gray_photo(image: np.ndarray) -> np.ndarray:
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return tone(gray)


def thumbnail(array: np.ndarray, size: int = 1550) -> np.ndarray:
    h, w = array.shape[:2]
    scale = min(1.0, size / max(w, h))
    if scale == 1:
        return array
    dimensions = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv.resize(array, dimensions, interpolation=cv.INTER_AREA)


def lens_masks(gray, polygon=None):
    if polygon is not None:
        mask = np.zeros_like(gray)
        cv.fillPoly(mask, [np.asarray(polygon, np.int32)], 255)
        if cv.countNonZero(mask) < 100:
            raise ValueError("Рабочий контур слишком мал.")
        return mask, mask, True

    small = thumbnail(gray, 1000)
    h, w = small.shape
    smooth = cv.GaussianBlur(small, (5, 5), 1.1)
    _, binary = cv.threshold(smooth, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    frame_size = h * w
    candidates = []
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))

    for mask in (binary, cv.bitwise_not(binary)):
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
        for points in contours:
            area = cv.contourArea(points)
            x, y, cw, ch = cv.boundingRect(points)
            sides = sum((x <= 1, y <= 1, x + cw >= w - 1, y + ch >= h - 1))
            if (0.06 * frame_size < area < 0.94 * frame_size
                    and min(cw, ch) > 0.22 * min(h, w) and sides <= 1):
                candidates.append((area, points))

    if not candidates:
        mask = np.full_like(gray, 255)
        return mask, mask, False

    contour = max(candidates, key=lambda item: item[0])[1]
    scale = np.array([gray.shape[1] / w, gray.shape[0] / h])
    points = np.rint(contour * scale).astype(np.int32)
    actual = np.zeros_like(gray)
    cv.drawContours(actual, [points], -1, 255, cv.FILLED)
    expected = actual

    if len(contour) >= 5:
        model = cv.fitEllipse(contour)
        ellipse = np.zeros_like(small)
        cv.ellipse(ellipse, model, 255, cv.FILLED)
        current = np.zeros_like(small)
        cv.drawContours(current, [contour], -1, 255, cv.FILLED)
        overlap = cv.countNonZero(cv.bitwise_and(current, ellipse))
        union = cv.countNonZero(cv.bitwise_or(current, ellipse))
        if union and overlap / union > 0.94 and max(model[1]) < 1.12 * max(h, w):
            expected = cv.resize(
                ellipse, (gray.shape[1], gray.shape[0]), interpolation=cv.INTER_NEAREST
            )
    return actual, expected, True


def measure(mask, x, y, gray, kind=None):
    contours, hierarchy = cv.findContours(mask, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    points = np.concatenate(contours)
    _, (a, b), angle = cv.minAreaRect(points)
    length, width = max(a, b) + 1, min(a, b) + 1
    perimeter = sum(cv.arcLength(contour, True) for contour in contours)
    area = cv.countNonZero(mask)
    moment = cv.moments(mask, binaryImage=True)
    elongation = length / width
    circularity = min(1.0, 4 * math.pi * area / max(1, perimeter**2))
    filled_ring = any(
        hierarchy[0, i, 3] >= 0 and cv.contourArea(contour) > 0.28 * area
        for i, contour in enumerate(contours)
    )

    h, w = mask.shape
    pad = 7
    y0, x0 = max(0, y-pad), max(0, x-pad)
    y1, x1 = min(gray.shape[0], y+h+pad), min(gray.shape[1], x+w+pad)
    crop = gray[y0:y1, x0:x1]
    full = np.zeros_like(crop)
    full[y-y0:y-y0+h, x-x0:x-x0+w] = mask
    ring = cv.subtract(cv.dilate(full, np.ones((9, 9), np.uint8)), full)
    inside = cv.mean(crop, mask=full)[0]
    outside = cv.mean(crop, mask=ring)[0] if cv.countNonZero(ring) else inside
    contrast = (inside - outside) * 100 / 255

    if kind is None:
        if filled_ring and elongation < 1.7:
            kind = "Пузырёк"
        elif length >= 12 and circularity < 0.22 and elongation >= 2.4:
            kind = "Царапина" if elongation >= 8 else "Трещина"
        elif circularity >= 0.68 and elongation < 1.8 and abs(contrast) >= 4:
            kind = "Включение"
        elif area >= 40 and circularity < 0.65 and abs(contrast) >= 7:
            kind = "Загрязнение"
        else:
            kind = "Неопределённый дефект"

    return Defect(
        kind, x + moment["m10"]/area, y + moment["m01"]/area, length, width,
        area, perimeter, 2 * math.sqrt(area/math.pi), (angle + (90 if b > a else 0)) % 180,
        contrast, (x, y, w, h), mask,
    )


def components(binary, minimum, maximum):
    count, labels, stats, _ = cv.connectedComponentsWithStats(binary)
    indices = sorted(range(1, count), key=lambda i: -stats[i, cv.CC_STAT_AREA])
    kept = 0
    for i in indices:
        x, y, w, h, area = map(int, stats[i])
        if minimum <= area <= maximum:
            yield cv.compare(labels[y:y+h, x:x+w], int(i), cv.CMP_EQ), x, y
            kept += 1
            if kept >= 400:
                break


def detect(image, method, polarity, threshold, minimum, polygon=None):
    gray = gray_photo(image)
    actual, expected, reliable = lens_masks(gray, polygon)
    lens_area = cv.countNonZero(expected)
    width = max(9, min(29, int(math.sqrt(lens_area) / 42) | 1))
    processed = cv.medianBlur(gray, 3)
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (width, width))
    bright = cv.morphologyEx(processed, cv.MORPH_TOPHAT, kernel)
    dark = cv.morphologyEx(processed, cv.MORPH_BLACKHAT, kernel)
    response = bright if polarity == 1 else dark if polarity == 2 else cv.max(bright, dark)
    edges = cv.Canny(processed, 25, 82)

    if method == 2:
        near_edge = cv.dilate(edges, np.ones((3, 3), np.uint8))
        response = cv.bitwise_and(response, near_edge)

    domain = cv.erode(actual, kernel)
    glare = cv.dilate(cv.compare(gray, 250, cv.CMP_GE), np.ones((7, 7), np.uint8))
    cv.subtract(domain, glare, dst=domain)
    cv.bitwise_and(response, domain, dst=response)

    if threshold == 0:
        values = response[::3, ::3][domain[::3, ::3] > 0]
        if values.size:
            mid = np.median(values)
            noise = np.median(np.abs(values.astype(np.float32) - mid))
            threshold = max(10, float(mid + 6 * noise))
        else:
            threshold = 10

    binary = cv.compare(response, threshold, cv.CMP_GE)
    binary = cv.morphologyEx(binary, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cv.bitwise_and(binary, domain, dst=binary)
    found = [
        measure(mask, x, y, gray)
        for mask, x, y in components(binary, minimum, max(minimum, int(lens_area * 0.05)))
    ]

    if method == 0:
        low = thumbnail(processed, 750)
        weights = thumbnail(actual, 750).astype(np.float32) / 255
        sigma = max(5, 20 * low.shape[1] / gray.shape[1])
        smooth = cv.GaussianBlur(low.astype(np.float32) * weights, (0, 0), sigma)
        support = cv.GaussianBlur(weights, (0, 0), sigma)
        smooth = cv.convertScaleAbs(smooth / np.maximum(support, 0.01))
        background = cv.resize(smooth, (gray.shape[1], gray.shape[0]))
        if polarity == 1:
            broad = cv.subtract(processed, background)
        elif polarity == 2:
            broad = cv.subtract(background, processed)
        else:
            broad = cv.absdiff(processed, background)
        broad = cv.compare(broad, max(9, threshold * 0.8), cv.CMP_GE)
        cv.bitwise_and(broad, domain, dst=broad)
        broad = cv.morphologyEx(broad, cv.MORPH_OPEN, np.ones((5, 5), np.uint8))
        for mask, x, y in components(broad, max(120, minimum), int(lens_area * 0.035)):
            h, w = mask.shape
            overlap = cv.countNonZero(cv.bitwise_and(mask, binary[y:y+h, x:x+w]))
            if overlap < 0.28 * cv.countNonZero(mask):
                found.append(measure(mask, x, y, gray, "Неоднородность"))

    if expected is not actual:
        gap = cv.subtract(expected, cv.dilate(actual, np.ones((7, 7), np.uint8)))
        for mask, x, y in components(gap, max(minimum, 65), int(lens_area * 0.012)):
            if min(mask.shape) >= 4:
                found.append(measure(mask, x, y, gray, "Скол"))

    return Result(
        actual, expected, processed, response, edges,
        sorted(found, key=lambda item: (item.y, item.x)), reliable,
    )


def demo_photo():
    y, x = np.ogrid[:720, :950]
    radius = np.hypot((x-475)/305, (y-360)/293)
    pixels = np.where(radius < 1, 146 + (x-475)*0.07 - (y-360)*0.04, 25)
    noise = np.random.default_rng(42).normal(0, 0.45, pixels.shape)
    gray = np.uint8(np.clip(pixels + noise, 0, 255))
    cv.line(gray, (286, 430), (475, 230), 68, 4)
    cv.polylines(
        gray, [np.array([[535, 240], [565, 274], [553, 290], [597, 333]])], False, 73, 4
    )
    cv.circle(gray, (460, 466), 10, 76, cv.FILLED)
    cv.circle(gray, (339, 267), 16, 212, 3)
    cv.ellipse(gray, (577, 463), (20, 12), 23, 0, 360, 183, cv.FILLED)
    cv.fillPoly(
        gray, [np.array([[761, 330], [739, 363], [757, 398], [792, 398], [798, 330]])], 25
    )
    return gray


def qimage(array):
    if array.ndim == 2:
        array = np.ascontiguousarray(array)
        fmt = G.QImage.Format.Format_Grayscale8
    else:
        array = cv.cvtColor(array, cv.COLOR_BGR2RGB)
        fmt = G.QImage.Format.Format_RGB888
    return G.QImage(
        array.data, array.shape[1], array.shape[0], array.strides[0], fmt
    ).copy()


class Canvas(W.QGraphicsView):
    point = C.Signal(float, float)
    coordinates = C.Signal(str)

    def __init__(self):
        super().__init__()
        self.setScene(W.QGraphicsScene(self))
        self.setBackgroundBrush(G.QColor("#101820"))
        self.setRenderHint(G.QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(W.QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(W.QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMouseTracking(True)
        self.drawing = False

    def wheelEvent(self, event):
        factor = 1.18 if event.angleDelta().y() > 0 else 1 / 1.18
        if 0.01 < self.transform().m11() * factor < 40:
            self.scale(factor, factor)
        event.accept()

    def mouseMoveEvent(self, event):
        point = self.mapToScene(event.position().toPoint())
        self.coordinates.emit(f"X {point.x():.0f} px   Y {point.y():.0f} px")
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        if self.drawing and event.button() == C.Qt.MouseButton.LeftButton:
            point = self.mapToScene(event.position().toPoint())
            if self.sceneRect().contains(point):
                self.point.emit(point.x(), point.y())
            return
        super().mousePressEvent(event)


class AnalysisJob(C.QThread):
    completed = C.Signal(object)
    failed = C.Signal(str)

    def __init__(self, path_or_image, options, parent):
        super().__init__(parent)
        self.source = path_or_image
        self.options = options

    def run(self):
        try:
            image = load_photo(self.source) if isinstance(self.source, Path) else self.source
            self.completed.emit((image, detect(image, *self.options)))
        except Exception as error:
            self.failed.emit(str(error))


class LensVision(W.QMainWindow):
    columns = [
        "Тип", "X, px", "Y, px", "Длина", "Ширина", "Площадь",
        "Периметр", "Экв. диаметр", "Угол, °", "Контраст, %",
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("LensVision · контроль линз")
        self.resize(1250, 800)
        self.setAcceptDrops(True)
        self.image = self.result = self.job = None
        self.source = "Демонстрационная линза"
        self.scale_mm = None
        self.roi_points = None
        self.pending = []
        self.tool = None

        panel = W.QWidget()
        self.setCentralWidget(panel)
        root = W.QVBoxLayout(panel)
        top = W.QHBoxLayout()
        root.addLayout(top)
        for title, action in (
            ("Открыть снимок", self.open_image),
            ("Демо", self.demo),
            ("Анализ", self.analyze_again),
            ("Вписать", self.fit),
            ("Масштаб…", self.calibration),
            ("Эталонный отрезок", lambda: self.start_tool("scale")),
            ("Граница линзы", lambda: self.start_tool("roi")),
            ("Полный экран", self.fullscreen),
        ):
            top.addWidget(self.button(title, action))
        top.addStretch()

        split = W.QSplitter(C.Qt.Orientation.Horizontal)
        root.addWidget(split, 1)
        self.canvas = Canvas()
        self.canvas.point.connect(self.add_point)
        self.canvas.coordinates.connect(self.statusBar().showMessage)
        split.addWidget(self.canvas)
        right = W.QWidget()
        right.setMinimumWidth(360)
        split.addWidget(right)
        split.setSizes([850, 400])
        controls = W.QVBoxLayout(right)
        form = W.QFormLayout()
        controls.addLayout(form)

        self.method = self.combo(["Многомасштабный", "Локальный контраст", "Границы Canny"])
        self.polarity = self.combo(["Светлые и тёмные", "Светлые", "Тёмные"])
        self.threshold = self.spin(0, 150, 0)
        self.threshold.setSpecialValueText("Авто")
        self.minimum = self.spin(2, 100000, 10)
        self.max_count = self.spin(0, 500, 15)
        self.max_damage = W.QDoubleSpinBox()
        self.max_damage.setRange(0, 100)
        self.max_damage.setDecimals(3)
        self.max_damage.setValue(1.0)
        self.mode = self.combo([
            "Дефекты", "Оригинал", "Предобработка", "Контраст",
            "Границы", "Маска дефектов", "Рабочая область", "До / после",
        ])
        self.units = self.combo(["px", "мм", "мкм"])
        self.mode.currentIndexChanged.connect(self.render)
        self.units.currentIndexChanged.connect(self.render)
        self.max_count.valueChanged.connect(self.summary)
        self.max_damage.valueChanged.connect(self.summary)
        for title, widget in (
            ("Конвейер", self.method),
            ("Полярность", self.polarity),
            ("Порог", self.threshold),
            ("Мин. площадь, px²", self.minimum),
            ("Макс. дефектов", self.max_count),
            ("Макс. повреждение, %", self.max_damage),
            ("Вид", self.mode),
            ("Единицы", self.units),
        ):
            form.addRow(title, widget)

        self.stats = W.QLabel("Откройте снимок или нажмите «Демо».")
        self.stats.setWordWrap(True)
        controls.addWidget(self.stats)

        self.table = W.QTableWidget(0, len(self.columns))
        self.table.setHorizontalHeaderLabels(self.columns)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setColumnWidth(0, 146)
        self.table.itemSelectionChanged.connect(self.focus_defect)
        controls.addWidget(self.table, 1)

        for actions in (
            (
                ("Добавить", lambda: self.start_tool("defect")),
                ("Изменить тип", self.change_type),
                ("Удалить", self.remove_defect),
            ),
            (
                ("Графики", self.show_graphs),
                ("Эталонная маска", self.load_reference),
                ("Снять ручной контур", self.reset_roi),
            ),
            (
                ("CSV", lambda: self.export("csv")),
                ("PDF", lambda: self.export("pdf")),
                ("JSON", lambda: self.export("json")),
                ("PNG", lambda: self.export("png")),
            ),
        ):
            buttons = W.QHBoxLayout()
            for title, action in actions:
                buttons.addWidget(self.button(title, action))
            controls.addLayout(buttons)
        self.statusBar().showMessage("Готово")

    @staticmethod
    def button(title, action):
        button = W.QPushButton(title)
        button.clicked.connect(action)
        return button

    @staticmethod
    def combo(values):
        box = W.QComboBox()
        box.addItems(values)
        return box

    @staticmethod
    def spin(minimum, maximum, value):
        box = W.QSpinBox()
        box.setRange(minimum, maximum)
        box.setValue(value)
        return box

    def open_image(self):
        if self.job:
            return
        path, _ = W.QFileDialog.getOpenFileName(self, "Выберите снимок линзы", "", FILE_FILTER)
        if path:
            self.open_path(Path(path))

    def open_path(self, path):
        if not self.job:
            self.reset_state(path.name)
            self.launch(path)

    def demo(self):
        if not self.job:
            self.reset_state("Демонстрационная линза")
            self.launch(demo_photo())

    def reset_state(self, source):
        self.source = source
        self.image = self.result = None
        self.scale_mm = None
        self.roi_points = None
        self.tool = None
        self.pending.clear()
        self.canvas.drawing = False
        self.canvas.setDragMode(W.QGraphicsView.DragMode.ScrollHandDrag)
        self.canvas.scene().clear()
        self.stats.setText("Откройте снимок или нажмите «Демо».")
        self.units.setCurrentIndex(0)
        self.table.setRowCount(0)

    def analyze_again(self):
        if self.image is not None and not self.job:
            self.launch(self.image)

    def launch(self, source):
        options = (
            self.method.currentIndex(), self.polarity.currentIndex(), self.threshold.value(),
            self.minimum.value(), self.roi_points,
        )
        self.job = AnalysisJob(source, options, self)
        self.job.completed.connect(self.loaded)
        self.job.failed.connect(self.failed)
        self.job.finished.connect(self.finished)
        self.centralWidget().setEnabled(False)
        self.statusBar().showMessage("Анализ снимка…")
        self.job.start()

    @C.Slot(object)
    def loaded(self, pair):
        self.image, self.result = pair
        self.render()
        self.fit()

    @C.Slot(str)
    def failed(self, message):
        W.QMessageBox.warning(self, "LensVision", message)

    @C.Slot()
    def finished(self):
        self.job.deleteLater()
        self.job = None
        self.centralWidget().setEnabled(True)
        self.statusBar().showMessage("Готово")

    def fit(self):
        if self.image is not None:
            self.canvas.fitInView(self.canvas.sceneRect(), C.Qt.AspectRatioMode.KeepAspectRatio)

    def fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def dragEnterEvent(self, event):
        if not self.job and any(u.isLocalFile() for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            path = Path(url.toLocalFile())
            if url.isLocalFile() and path.suffix.lower() in FORMATS:
                self.open_path(path)
                event.acceptProposedAction()
                break

    def closeEvent(self, event):
        if self.job:
            self.statusBar().showMessage("Дождитесь завершения анализа.")
            event.ignore()
        else:
            event.accept()

    def factor(self):
        index = self.units.currentIndex()
        if not self.scale_mm or index == 0:
            return 1.0, "px"
        return (self.scale_mm, "мм") if index == 1 else (self.scale_mm * 1000, "мкм")

    def calibration(self):
        if self.result is None:
            return
        modes = ["Ввести мм/px", "По диаметру линзы", "Сбросить"]
        choice, ok = W.QInputDialog.getItem(self, "Калибровка", "Способ", modes, 0, False)
        if not ok:
            return
        if choice == modes[2]:
            self.scale_mm = None
            self.units.setCurrentIndex(0)
            self.render()
            return
        if choice == modes[1] and not self.result.trusted_roi:
            self.failed("Сначала задайте рабочую область линзы.")
            return

        prompt = "Миллиметры на пиксель" if choice == modes[0] else "Реальный диаметр, мм"
        default = 0.01 if choice == modes[0] else 25.0
        value, ok = W.QInputDialog.getDouble(self, "Калибровка", prompt, default, 0.000001, 1e6, 6)
        if ok:
            pixels = 2 * math.sqrt(cv.countNonZero(self.result.expected) / math.pi)
            self.scale_mm = value if choice == modes[0] else value / pixels
            self.units.setCurrentIndex(1)
            self.render()

    def start_tool(self, name):
        if self.result is None:
            return
        self.pending.clear()
        self.tool = name
        self.canvas.drawing = True
        self.canvas.setDragMode(W.QGraphicsView.DragMode.NoDrag)
        self.canvas.setFocus()
        messages = {
            "scale": "Укажите две точки известного отрезка.",
            "roi": "Укажите вершины. Enter завершает контур, Esc отменяет.",
            "defect": "Укажите два противоположных угла рамки дефекта.",
        }
        self.stats.setText(messages[name])

    def add_point(self, x, y):
        x = min(round(x), self.image.shape[1]-1)
        y = min(round(y), self.image.shape[0]-1)
        self.pending.append((x, y))
        if self.tool == "roi":
            self.statusBar().showMessage(f"Вершин: {len(self.pending)}. Завершите по Enter.")
        elif len(self.pending) == 2:
            self.complete_tool()

    def keyPressEvent(self, event):
        if self.tool and event.key() in (C.Qt.Key.Key_Return, C.Qt.Key.Key_Enter):
            self.complete_tool()
        elif self.tool and event.key() == C.Qt.Key.Key_Escape:
            self.clear_tool()
        elif event.key() == C.Qt.Key.Key_F11:
            self.fullscreen()
        else:
            super().keyPressEvent(event)

    def clear_tool(self):
        self.pending.clear()
        self.tool = None
        self.canvas.drawing = False
        self.canvas.setDragMode(W.QGraphicsView.DragMode.ScrollHandDrag)
        self.summary()

    def complete_tool(self):
        points, tool = self.pending.copy(), self.tool
        if len(points) < (3 if tool == "roi" else 2):
            return
        self.clear_tool()

        if tool == "roi":
            self.roi_points = points
            self.analyze_again()
        elif tool == "scale":
            distance = math.dist(*points)
            if distance > 0:
                value, ok = W.QInputDialog.getDouble(
                    self, "Калибровка", "Длина в мм", 1.0, 0.000001, 1e6, 6
                )
                if ok:
                    self.scale_mm = value / distance
                    self.units.setCurrentIndex(1)
                    self.render()
        elif tool == "defect":
            (ax, ay), (bx, by) = points
            x, y = min(ax, bx), min(ay, by)
            right, bottom = max(ax, bx) + 1, max(ay, by) + 1
            roi = self.result.roi[y:bottom, x:right]
            contours, _ = cv.findContours(roi, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            if not contours or not cv.countNonZero(roi):
                return
            xx, yy, w, h = cv.boundingRect(np.concatenate(contours))
            self.result.defects.append(measure(
                roi[yy:yy+h, xx:xx+w].copy(), x+xx, y+yy,
                gray_photo(self.image), "Неопределённый дефект",
            ))
            self.render()

    def reset_roi(self):
        if self.result is not None and self.roi_points is not None:
            self.roi_points = None
            self.clear_tool()
            self.analyze_again()

    def selected(self):
        index = self.table.currentRow()
        return index if self.result and 0 <= index < len(self.result.defects) else None

    def focus_defect(self):
        index = self.selected()
        if index is not None:
            obj = self.result.defects[index]
            self.canvas.centerOn(obj.x, obj.y)

    def change_type(self):
        index = self.selected()
        if index is None:
            return
        obj = self.result.defects[index]
        kinds = list(COLORS)
        choice, ok = W.QInputDialog.getItem(
            self, "Классификация", "Предполагаемый тип", kinds, kinds.index(obj.kind), False
        )
        if ok:
            obj.kind = choice
            self.render()

    def remove_defect(self):
        index = self.selected()
        if index is not None:
            del self.result.defects[index]
            self.render()

    def summary(self):
        if self.result is None:
            return
        count = len(self.result.defects)
        damage = self.result.damage()
        if count > self.max_count.value() or damage > self.max_damage.value():
            text = "Не годна по заданным допускам"
        elif not self.result.trusted_roi or any(
            obj.kind == "Неопределённый дефект" for obj in self.result.defects
        ):
            text = "Требуется дополнительная проверка"
        else:
            text = "Годна по заданным допускам"
        scale, unit = self.factor()
        longest = max((obj.length * scale for obj in self.result.defects), default=0.0)
        self.stats.setText(
            f"{text}\nОбъекты: {count} · повреждено {damage:.3f} % · "
            f"макс. длина {longest:.3g} {unit}"
        )

    def render(self, *_):
        if self.image is None or self.result is None:
            return
        scene = self.canvas.scene()
        scene.clear()
        h, w = self.image.shape[:2]
        scene.setSceneRect(0, 0, w, h)
        mode = self.mode.currentIndex()
        result = self.result
        layers = {
            2: result.processed,
            3: result.contrast,
            4: result.edges,
            6: result.roi,
        }
        if mode == 5:
            array = thumbnail(result.mask())
        elif mode in layers:
            array = thumbnail(layers[mode])
        else:
            array = tone(thumbnail(self.image))

        item = scene.addPixmap(G.QPixmap.fromImage(qimage(array)))
        transform = G.QTransform.fromScale(w / array.shape[1], h / array.shape[0])
        item.setTransform(transform)
        scale, unit = self.factor()

        if mode in (0, 7):
            clip = None
            if mode == 7:
                clip = scene.addRect(w/2, 0, w/2, h, G.QPen(C.Qt.PenStyle.NoPen))
                clip.setFlag(W.QGraphicsItem.GraphicsItemFlag.ItemClipsChildrenToShape)
                scene.addLine(w/2, 0, w/2, h, G.QPen(G.QColor("#65dfd4"), 2))
            for number, obj in enumerate(result.defects, 1):
                x, y, bw, bh = obj.box
                ink = G.QColor(COLORS[obj.kind])
                pen = G.QPen(ink, 1.5)
                pen.setCosmetic(True)
                rect = scene.addRect(x-3, y-3, bw+6, bh+6, pen)
                tag = scene.addSimpleText(f"#{number}  {obj.length * scale:.3g} {unit}")
                tag.setBrush(ink)
                tag.setPos(x, max(0, y-22))
                if clip is not None:
                    rect.setParentItem(clip)
                    tag.setParentItem(clip)

        self.table.blockSignals(True)
        self.table.setRowCount(len(result.defects))
        for index, obj in enumerate(result.defects):
            for col, value in enumerate(obj.values(scale)):
                cell = W.QTableWidgetItem(f"{value:.5g}" if isinstance(value, float) else str(value))
                if col == 0:
                    cell.setForeground(G.QColor(COLORS[obj.kind]))
                self.table.setItem(index, col, cell)
        self.table.blockSignals(False)
        self.summary()

    def plot(self):
        figure = Figure(figsize=(9, 4), layout="constrained")
        hist, sizes = figure.subplots(1, 2)
        gray = gray_photo(self.image)
        crop = gray[::2, ::2][self.result.roi[::2, ::2] > 0]
        hist.hist(crop, bins=40, color="#228594")
        hist.set(title="Яркость рабочей области", xlabel="Яркость", ylabel="Количество")
        factor, unit = self.factor()
        sizes.hist([obj.length * factor for obj in self.result.defects], bins=12, color="#5578b8")
        sizes.set(title="Размеры дефектов", xlabel=f"Длина, {unit}", ylabel="Количество")
        return figure

    def show_graphs(self):
        if self.result is None:
            return
        dialog = W.QDialog(self)
        dialog.setWindowTitle("LensVision · графики")
        dialog.resize(850, 420)
        W.QVBoxLayout(dialog).addWidget(FigureCanvasQTAgg(self.plot()))
        dialog.exec()

    def load_reference(self):
        if self.result is None:
            return
        path, _ = W.QFileDialog.getOpenFileName(self, "Выберите эталонную маску", "", FILE_FILTER)
        if not path:
            return
        try:
            image = load_photo(Path(path))
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image
            predicted = self.result.mask() > 0
            if gray.shape != predicted.shape:
                raise ValueError("Маска должна совпадать по размеру со снимком.")
            truth = (gray > 0) & (self.result.expected > 0)
            tp = int(np.count_nonzero(truth & predicted))
            positives = int(np.count_nonzero(predicted))
            labels = int(np.count_nonzero(truth))
            ratios = (
                ("Precision", tp, positives),
                ("Recall", tp, labels),
                ("F1", 2*tp, positives+labels),
                ("IoU", tp, positives+labels-tp),
            )
            lines = [f"{name}: {n/d:.4f}" if d else f"{name}: —" for name, n, d in ratios]
            W.QMessageBox.information(self, "Эталонная маска", "\n".join(lines))
        except Exception as error:
            self.failed(str(error))

    def marked_photo(self):
        array = tone(self.image)
        output = cv.cvtColor(array, cv.COLOR_GRAY2BGR) if array.ndim == 2 else array.copy()
        for index, obj in enumerate(self.result.defects, 1):
            x, y, w, h = obj.box
            col = G.QColor(COLORS[obj.kind])
            ink = (col.blue(), col.green(), col.red())
            cv.rectangle(output, (x, y), (x+w, y+h), ink, 2)
            cv.putText(output, str(index), (x, max(15, y-4)), cv.FONT_HERSHEY_SIMPLEX, 0.65, ink, 2)
        return output

    def export(self, extension):
        if self.result is None:
            return
        name, _ = W.QFileDialog.getSaveFileName(
            self, "Сохранить результат", f"LensVision.{extension}", f"Файл (*.{extension})"
        )
        if not name:
            return
        try:
            self.write_export(Path(name).with_suffix(f".{extension}"), extension)
            self.statusBar().showMessage("Файл сохранён")
        except Exception as error:
            self.failed(str(error))

    def write_export(self, path, extension):
        factor, unit = self.factor()
        rows = [obj.values(factor) for obj in self.result.defects]
        headers = self.columns.copy()
        for index in (3, 4, 5, 6, 7):
            headers[index] += f", {unit}" + ("²" if index == 5 else "")

        if extension == "csv":
            with path.open("w", newline="", encoding="utf-8-sig") as file:
                writer = csv.writer(file, delimiter=";")
                writer.writerow(["№", *headers])
                writer.writerows([[i, *row] for i, row in enumerate(rows, 1)])
        elif extension == "json":
            record = {
                "image": self.source,
                "unit": unit,
                "mm_per_px": self.scale_mm,
                "damage_percent": self.result.damage(),
                "limitations": NOTE,
                "defects": [dict(zip(headers, row)) for row in rows],
            }
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        elif extension == "png":
            ok, data = cv.imencode(".png", self.marked_photo())
            if not ok:
                raise OSError("Не удалось создать PNG.")
            data.tofile(path)
        else:
            report = Figure(figsize=(11.7, 8.3), layout="constrained")
            report.suptitle(f"LensVision · {self.source}", fontsize=18)
            axes = report.subplots(2, 1, gridspec_kw={"height_ratios": [4, 1]})
            marked = cv.cvtColor(thumbnail(self.marked_photo()), cv.COLOR_BGR2RGB)
            axes[0].imshow(marked)
            axes[0].axis("off")
            axes[1].axis("off")
            axes[1].text(
                0, 0.95,
                f"{datetime.now():%d.%m.%Y %H:%M}\n{self.stats.text()}\n{NOTE}",
                va="top", fontsize=10, wrap=True,
            )
            with PdfPages(path) as pdf:
                pdf.savefig(report)
                pdf.savefig(self.plot())
                for start in range(0, len(rows), 20):
                    page = Figure(figsize=(11.7, 8.3))
                    page.subplots_adjust(left=0.03, right=0.97, top=0.93, bottom=0.07)
                    axis = page.subplots()
                    axis.axis("off")
                    cells = [
                        [i, *[f"{v:.4g}" if isinstance(v, float) else v for v in row]]
                        for i, row in enumerate(rows[start:start+20], start + 1)
                    ]
                    pdf_headers = [
                        header.replace(", ", ",\n").replace("Экв. диаметр", "Экв.\nдиаметр")
                        for header in headers
                    ]
                    grid = axis.table(
                        cellText=cells, colLabels=["№", *pdf_headers], loc="center",
                        colWidths=[0.035, 0.22, 0.075, 0.075, 0.085, 0.085,
                                   0.085, 0.09, 0.095, 0.073, 0.082],
                    )
                    grid.auto_set_font_size(False)
                    grid.set_fontsize(8)
                    grid.scale(1.0, 1.35)
                    for column in range(len(headers) + 1):
                        cell = grid[(0, column)]
                        cell.set_height(cell.get_height() * 2.4)
                        cell.set_facecolor("#e6eef4")
                        cell.set_text_props(weight="bold")
                    pdf.savefig(page)


STYLE = """
QMainWindow, QDialog, QWidget {
    background: #18212b; color: #e5eef7; font-size: 13px;
}
QPushButton, QComboBox, QSpinBox, QDoubleSpinBox {
    background: #253747; color: #eef6fa; border: 1px solid #405767;
    border-radius: 5px; padding: 5px;
}
QPushButton:hover { background: #34576a; }
QPushButton:disabled { color: #8394a2; }
QHeaderView::section { background: #2a4357; color: #e1edf6; padding: 5px; }
QTableWidget { background: #121b23; selection-background-color: #37576d; }
"""


if __name__ == "__main__":
    app = W.QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = LensVision()
    window.show()
    app.exec()