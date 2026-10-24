import sys
import json
import re
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QToolBar, QAction, QTableWidget, QTableWidgetItem, QFileDialog,
    QAbstractItemView, QHeaderView, QInputDialog, QColorDialog,
    QSplitter, QStatusBar, QMessageBox, QTextEdit, QPushButton
)
from PyQt5.QtCore import Qt, QPointF, QRectF, QSize, QSizeF
from PyQt5.QtGui import QPainter, QPen, QBrush, QColor, QIcon, QCursor, QFont

# --- Constants ---
SHAPE_TYPE_DISK = 0
SHAPE_TYPE_RECT = 1
HANDLE_SIZE = 10

# --- Shape Classes ---
class SceneObject:
    """Base class for objects in the scene. All coordinates are in world space."""
    _id_counter = 0

    def __init__(self, x, y, dx, dy, color):
        self.obj_id = f"Obj.{SceneObject._id_counter}"
        SceneObject._id_counter += 1
        self.pos = QPointF(x, y)
        self.size = QPointF(dx, dy)
        self.selected = False
        self.color = color

    def get_bounding_box(self):
        return QRectF(self.pos.x() - self.size.x() / 2, self.pos.y() - self.size.y() / 2, self.size.x(), self.size.y())

    def draw_selection_handles(self, painter, view_transform):
        if not self.selected: return
        
        bbox_view = view_transform.mapRect(self.get_bounding_box())
        painter.setPen(QPen(QColor("red"), 1, Qt.DashLine))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(bbox_view)

        painter.setBrush(QBrush(QColor("red")))
        for handle in self.get_resize_handles(view_transform):
            painter.drawRect(handle)

    def get_resize_handles(self, view_transform):
        bbox_view = view_transform.mapRect(self.get_bounding_box())
        hs = HANDLE_SIZE
        hsh = hs / 2
        
        handles = [
            QRectF(bbox_view.topLeft().x() - hsh, bbox_view.topLeft().y() - hsh, hs, hs),
            QRectF(bbox_view.topRight().x() - hsh, bbox_view.topRight().y() - hsh, hs, hs),
            QRectF(bbox_view.bottomLeft().x() - hsh, bbox_view.bottomLeft().y() - hsh, hs, hs),
            QRectF(bbox_view.bottomRight().x() - hsh, bbox_view.bottomRight().y() - hsh, hs, hs),
            QRectF(bbox_view.center().x() - hsh, bbox_view.top() - hsh, hs, hs),
            QRectF(bbox_view.center().x() - hsh, bbox_view.bottom() - hsh, hs, hs),
            QRectF(bbox_view.left() - hsh, bbox_view.center().y() - hsh, hs, hs),
            QRectF(bbox_view.right() - hsh, bbox_view.center().y() - hsh, hs, hs),
        ]
        return handles

    def get_handle_at(self, point_view, view_transform):
        for i, handle in enumerate(self.get_resize_handles(view_transform)):
            if handle.contains(point_view):
                return i
        return -1

    def draw(self, painter, view_transform):
        raise NotImplementedError

    def contains(self, world_point):
        return self.get_bounding_box().contains(world_point)
        
    def resize(self, handle_index, world_pos):
        raise NotImplementedError

    def to_dict(self):
        return {
            "NAME": self.obj_id, "OBJ_TYPE": self.obj_type,
            "X": self.pos.x(), "Y": self.pos.y(), "Z": 0,
            "DX": self.size.x(), "DY": self.size.y(), "DZ": 0,
            "Color": self.color.name()
        }

class Disk(SceneObject):
    def __init__(self, x, y, radius):
        super().__init__(x, y, radius * 2, radius * 2, QColor(100, 100, 255, 128))
        self.obj_type = SHAPE_TYPE_DISK

    def draw(self, painter, view_transform):
        bbox_view = view_transform.mapRect(self.get_bounding_box())
        painter.setPen(QPen(Qt.black, 2))
        painter.setBrush(QBrush(self.color))
        painter.drawEllipse(bbox_view)
        
        painter.setPen(Qt.black)
        font = painter.font()
        font.setPointSize(16)
        painter.setFont(font)
        painter.drawText(bbox_view, Qt.AlignCenter, self.obj_id)
        
        self.draw_selection_handles(painter, view_transform)
        
    def resize(self, handle_index, world_pos):
        bbox = self.get_bounding_box()
        
        fixed_point, original_handle_point = QPointF(), QPointF()
        if handle_index in [0, 4, 6]: fixed_point, original_handle_point = bbox.bottomRight(), bbox.topLeft()
        elif handle_index in [1, 7]: fixed_point, original_handle_point = bbox.bottomLeft(), bbox.topRight()
        elif handle_index == 2: fixed_point, original_handle_point = bbox.topRight(), bbox.bottomLeft()
        elif handle_index in [3, 5]: fixed_point, original_handle_point = bbox.topLeft(), bbox.bottomRight()
        else: return

        direction_vec = original_handle_point - fixed_point
        mouse_vec = world_pos - fixed_point

        dir_mag_sq = direction_vec.x()**2 + direction_vec.y()**2
        if dir_mag_sq < 1e-9: return

        dot_prod = mouse_vec.x() * direction_vec.x() + mouse_vec.y() * direction_vec.y()
        scale = dot_prod / dir_mag_sq
        if scale < 0: scale = 0

        projected_vec = direction_vec * scale
        new_handle_pos = fixed_point + projected_vec
        
        diag_vec = new_handle_pos - fixed_point
        side = max(abs(diag_vec.x()), abs(diag_vec.y()))

        if side > 0.01:
            new_top_left = QPointF()
            if handle_index in [0, 4, 6]: new_top_left = QPointF(fixed_point.x() - side, fixed_point.y() - side)
            elif handle_index in [1, 7]: new_top_left = QPointF(fixed_point.x(), fixed_point.y() - side)
            elif handle_index == 2: new_top_left = QPointF(fixed_point.x() - side, fixed_point.y())
            elif handle_index in [3, 5]: new_top_left = fixed_point

            final_bbox = QRectF(new_top_left, QSizeF(side, side))
            self.pos = final_bbox.center()
            self.size = QPointF(side, side)


class Rectangle(SceneObject):
    def __init__(self, x, y, width, height):
        super().__init__(x, y, width, height, QColor(100, 255, 100, 128))
        self.obj_type = SHAPE_TYPE_RECT

    def draw(self, painter, view_transform):
        bbox_view = view_transform.mapRect(self.get_bounding_box())
        painter.setPen(QPen(Qt.black, 2))
        painter.setBrush(QBrush(self.color))
        painter.drawRect(bbox_view)

        painter.setPen(Qt.black)
        font = painter.font()
        font.setPointSize(16)
        painter.setFont(font)
        painter.drawText(bbox_view, Qt.AlignCenter, self.obj_id)

        self.draw_selection_handles(painter, view_transform)
        
    def resize(self, handle_index, world_pos):
        bbox = self.get_bounding_box()
        new_bbox = QRectF()

        if handle_index == 4: new_bbox = QRectF(QPointF(bbox.left(), world_pos.y()), bbox.bottomRight()).normalized()
        elif handle_index == 5: new_bbox = QRectF(bbox.topLeft(), QPointF(bbox.right(), world_pos.y())).normalized()
        elif handle_index == 6: new_bbox = QRectF(QPointF(world_pos.x(), bbox.top()), bbox.bottomRight()).normalized()
        elif handle_index == 7: new_bbox = QRectF(bbox.topLeft(), QPointF(world_pos.x(), bbox.bottom())).normalized()
        else:
            fixed_point, original_handle_point = QPointF(), QPointF()
            if handle_index == 0: fixed_point, original_handle_point = bbox.bottomRight(), bbox.topLeft()
            elif handle_index == 1: fixed_point, original_handle_point = bbox.bottomLeft(), bbox.topRight()
            elif handle_index == 2: fixed_point, original_handle_point = bbox.topRight(), bbox.bottomLeft()
            elif handle_index == 3: fixed_point, original_handle_point = bbox.topLeft(), bbox.bottomRight()
            else: return

            direction_vec = original_handle_point - fixed_point
            mouse_vec = world_pos - fixed_point

            dir_mag_sq = direction_vec.x()**2 + direction_vec.y()**2
            if dir_mag_sq < 1e-9: return

            dot_prod = mouse_vec.x() * direction_vec.x() + mouse_vec.y() * direction_vec.y()
            scale = dot_prod / dir_mag_sq
            if scale < 0: scale = 0

            projected_vec = direction_vec * scale
            new_handle_pos = fixed_point + projected_vec
            new_bbox = QRectF(fixed_point, new_handle_pos).normalized()

        if new_bbox.isValid() and new_bbox.width() > 0.01 and new_bbox.height() > 0.01:
            self.pos = new_bbox.center()
            self.size = QPointF(new_bbox.width(), new_bbox.height())

# --- Reorderable Table Widget ---
class ReorderableTableWidget(QTableWidget):
    def __init__(self, parent_window, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.parent_window = parent_window
        self.setDragDropMode(QAbstractItemView.InternalMove)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setDragDropOverwriteMode(False)

    def dropEvent(self, event):
        if not event.isAccepted() and event.source() == self:
            source_row = self.currentRow()
            target_item = self.itemAt(event.pos())
            dest_row = target_item.row() if target_item else -1

            if source_row != dest_row:
                self.parent_window.reorder_objects(source_row, dest_row)
                event.accept()

# --- Canvas Widget ---
class DrawingCanvas(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent_window = parent
        self.setMinimumSize(600, 400)
        self.setStyleSheet("background-color: white;")
        self.setMouseTracking(True)
        
        # self.world_rect = QRectF(-5.0, -5.0, 10.0, 10.0)
        self.world_rect = QRectF(-10.0, -10.0, 20.0, 20.0)
        self.objects = []
        self.current_tool = "select"
        self.action_state = "idle"
        
        self.start_point_view = QPointF()
        self.end_point_view = QPointF()
        
        self.selected_object = None
        self.resize_handle_index = -1
        self.move_offset_world = QPointF()

    def set_tool(self, tool):
        self.current_tool = tool
        self.parent_window.set_selected_object(None)

    def get_view_transform(self):
        class ViewTransform:
            def __init__(self, world_rect, widget_size):
                self.world_rect, self.widget_size = world_rect, widget_size
                scale_x = self.widget_size.width() / self.world_rect.width()
                scale_y = self.widget_size.height() / self.world_rect.height()
                self.scale = min(scale_x, scale_y)
                self.view_world_width = self.world_rect.width() * self.scale
                self.view_world_height = self.world_rect.height() * self.scale
                self.offset_x = (self.widget_size.width() - self.view_world_width) / 2
                self.offset_y = (self.widget_size.height() - self.view_world_height) / 2
            def map(self, world_pt):
                view_x = (world_pt.x() - self.world_rect.left()) * self.scale + self.offset_x
                view_y = (self.world_rect.bottom() - world_pt.y()) * self.scale + self.offset_y
                return QPointF(view_x, view_y)
            def mapRect(self, world_rect):
                # Map the corners manually due to Y-inversion
                top_left_view = self.map(world_rect.topLeft())
                bottom_right_view = self.map(world_rect.bottomRight())
                return QRectF(top_left_view, bottom_right_view)
            def inverse_map(self, view_pt):
                world_x = ((view_pt.x() - self.offset_x) / self.scale) + self.world_rect.left()
                world_y = self.world_rect.bottom() - ((view_pt.y() - self.offset_y) / self.scale)
                return QPointF(world_x, world_y)
        return ViewTransform(self.world_rect, self.size())

    def view_to_world(self, view_pt):
        return self.get_view_transform().inverse_map(view_pt)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), Qt.white)
        transform = self.get_view_transform()
        world_boundary_view = QRectF(transform.offset_x, transform.offset_y, transform.view_world_width, transform.view_world_height)
        painter.setPen(QPen(Qt.gray, 1))
        painter.drawRect(world_boundary_view)

        for obj in self.objects:
            obj.draw(painter, transform)

        if self.action_state == "drawing":
            painter.setPen(QPen(Qt.black, 1, Qt.DashLine))
            painter.setBrush(Qt.NoBrush)
            temp_rect = QRectF(self.start_point_view, self.end_point_view).normalized()
            if self.current_tool == "draw_disk":
                side = max(temp_rect.width(), temp_rect.height())
                preview_rect = QRectF(temp_rect.topLeft(), QSizeF(side, side))
                painter.drawEllipse(preview_rect)
            else:
                painter.drawRect(temp_rect)

    def mousePressEvent(self, event):
        pos_view = event.pos()
        pos_world = self.view_to_world(pos_view)
        self.start_point_view = pos_view
        
        if self.current_tool == "select":
            if self.selected_object:
                handle_index = self.selected_object.get_handle_at(pos_view, self.get_view_transform())
                if handle_index != -1:
                    self.action_state = "resizing"
                    self.resize_handle_index = handle_index
                    return
            obj_to_select = next((obj for obj in reversed(self.objects) if obj.contains(pos_world)), None)
            self.parent_window.set_selected_object(obj_to_select)
            if self.selected_object:
                self.action_state = "moving"
                self.move_offset_world = self.selected_object.pos - pos_world
        elif self.current_tool in ["draw_disk", "draw_rect"]:
            self.action_state = "drawing"
            self.parent_window.set_selected_object(None)

    def mouseDoubleClickEvent(self, event):
        pos_world = self.view_to_world(event.pos())
        obj_to_rename = next((obj for obj in reversed(self.objects) if obj.contains(pos_world)), None)
        if obj_to_rename:
            self.parent_window.rename_object(obj_to_rename)

    def mouseMoveEvent(self, event):
        pos_view, pos_world = event.pos(), self.view_to_world(event.pos())
        self.parent_window.update_status_bar(f"Cursor: ({pos_world.x():.2f}, {pos_world.y():.2f})")
        
        if self.action_state == "idle" and self.current_tool == "select":
            cursor = QCursor(Qt.ArrowCursor)
            if self.selected_object:
                handle_index = self.selected_object.get_handle_at(pos_view, self.get_view_transform())
                if handle_index != -1:
                    cursors = [Qt.SizeFDiagCursor, Qt.SizeBDiagCursor, Qt.SizeBDiagCursor, Qt.SizeFDiagCursor,
                               Qt.SizeVerCursor, Qt.SizeVerCursor, Qt.SizeHorCursor, Qt.SizeHorCursor]
                    cursor = QCursor(cursors[handle_index])
                elif self.selected_object.contains(pos_world):
                    cursor = QCursor(Qt.SizeAllCursor)
            self.setCursor(cursor)
        elif self.action_state in ["moving", "resizing", "drawing"]:
            if self.action_state == "moving" and self.selected_object:
                self.selected_object.pos = pos_world + self.move_offset_world
            elif self.action_state == "resizing" and self.selected_object:
                self.selected_object.resize(self.resize_handle_index, pos_world)
            elif self.action_state == "drawing":
                self.end_point_view = pos_view
            self.parent_window.mark_scene_as_modified()
            self.parent_window.update_object_table()
            self.update()

    def mouseReleaseEvent(self, event):
        if self.action_state == "drawing":
            self.end_point_view = event.pos()
            rect_view = QRectF(self.start_point_view, self.end_point_view).normalized()
            if rect_view.width() > 5 and rect_view.height() > 5:
                start_world, end_world = self.view_to_world(rect_view.topLeft()), self.view_to_world(rect_view.bottomRight())
                rect_world = QRectF(start_world, end_world).normalized()
                if self.current_tool == "draw_disk":
                    radius = min(rect_world.width(), rect_world.height()) / 2
                    self.objects.append(Disk(rect_world.center().x(), rect_world.center().y(), radius))
                else:
                    self.objects.append(Rectangle(rect_world.center().x(), rect_world.center().y(), rect_world.width(), rect_world.height()))
                self.parent_window.mark_scene_as_modified()
                self.parent_window.update_object_table()
            self.set_tool("select")
        self.action_state = "idle"
        self.resize_handle_index = -1
        self.update()

    def clear_scene(self):
        self.objects.clear()
        SceneObject._id_counter = 0
        self.parent_window.set_selected_object(None)
        self.update()

# --- Main Window ---
class EditorWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Motion Planning Environment Editor")
        self.setGeometry(100, 100, 1200, 800)
        self.scene_modified = False
        self.clipboard_object = None

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        self.canvas = DrawingCanvas(self)
        
        # Right panel with table and export text box
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        self.object_table = ReorderableTableWidget(self)
        self.export_textbox = QTextEdit()
        self.export_textbox.setReadOnly(False) # Allow pasting
        copy_button = QPushButton("Copy to Clipboard")
        copy_button.clicked.connect(self.copy_export_text)
        load_text_button = QPushButton("Load from Text")
        load_text_button.clicked.connect(self.load_scene_from_text)
        
        button_layout = QHBoxLayout()
        button_layout.addWidget(copy_button)
        button_layout.addWidget(load_text_button)

        right_layout.addWidget(self.object_table)
        right_layout.addWidget(self.export_textbox)
        right_layout.addLayout(button_layout)
        
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.canvas)
        splitter.addWidget(right_panel)
        splitter.setSizes([800, 400]) # Initial size distribution
        
        main_layout = QHBoxLayout(central_widget)
        main_layout.addWidget(splitter)

        self.object_table.setColumnCount(7)
        self.object_table.setHorizontalHeaderLabels(["NAME", "Type", "X", "Y'", "DX'", "DY'", "Color"])
        self.object_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.object_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.object_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.object_table.itemSelectionChanged.connect(self.sync_selection_from_table)

        self.setup_toolbar()
        self.setStatusBar(QStatusBar(self))

    def setup_toolbar(self):
        toolbar = QToolBar("Main Toolbar")
        self.addToolBar(toolbar)
        
        new_action = QAction(QIcon.fromTheme("document-new"), "New Scene", self)
        new_action.triggered.connect(self.new_scene)
        toolbar.addAction(new_action)

        load_action = QAction(QIcon.fromTheme("document-open"), "Load Scene", self)
        load_action.triggered.connect(self.load_scene)
        toolbar.addAction(load_action)

        save_action = QAction(QIcon.fromTheme("document-save"), "Save Scene", self)
        save_action.triggered.connect(self.save_scene)
        toolbar.addAction(save_action)
        toolbar.addSeparator()

        boundaries_action = QAction(QIcon.fromTheme("zoom-fit-best"), "Set World Config", self)
        boundaries_action.triggered.connect(self.set_world_boundaries)
        toolbar.addAction(boundaries_action)
        toolbar.addSeparator()
        
        disk_action = QAction(QIcon.fromTheme("draw-ellipse"), "Create Disk", self)
        disk_action.triggered.connect(lambda: self.canvas.set_tool("draw_disk"))
        toolbar.addAction(disk_action)

        rect_action = QAction(QIcon.fromTheme("draw-rectangle"), "Create Rectangle", self)
        rect_action.triggered.connect(lambda: self.canvas.set_tool("draw_rect"))
        toolbar.addAction(rect_action)
        toolbar.addSeparator()

        self.rename_action = QAction(QIcon.fromTheme("edit-rename"), "Rename Object", self)
        self.rename_action.triggered.connect(self.rename_object)
        self.rename_action.setEnabled(False)
        toolbar.addAction(self.rename_action)

        self.delete_action = QAction(QIcon.fromTheme("edit-delete"), "Delete Object", self)
        self.delete_action.triggered.connect(self.delete_object)
        self.delete_action.setEnabled(False)
        toolbar.addAction(self.delete_action)

        self.color_action = QAction(QIcon.fromTheme("format-fill-color"), "Change Color", self)
        self.color_action.triggered.connect(self.change_object_color)
        self.color_action.setEnabled(False)
        toolbar.addAction(self.color_action)

    def keyPressEvent(self, event):
        if self.canvas.selected_object:
            if event.key() == Qt.Key_Delete:
                self.delete_object()
            elif event.key() == Qt.Key_C and event.modifiers() == Qt.ControlModifier:
                self.copy_object()
        
        if event.key() == Qt.Key_V and event.modifiers() == Qt.ControlModifier:
            self.paste_object()
        
        super().keyPressEvent(event)

    def copy_object(self):
        if self.canvas.selected_object:
            self.clipboard_object = self.canvas.selected_object
            self.statusBar().showMessage(f"Object '{self.clipboard_object.obj_id}' copied.")

    def paste_object(self):
        if not self.clipboard_object: return
        original = self.clipboard_object
        offset = QPointF(0.2, 0.2)
        new_pos = original.pos + offset
        
        new_obj = None
        if isinstance(original, Disk):
            new_obj = Disk(new_pos.x(), new_pos.y(), original.size.x() / 2)
        elif isinstance(original, Rectangle):
            new_obj = Rectangle(new_pos.x(), new_pos.y(), original.size.x(), original.size.y())
        
        if new_obj:
            new_obj.color = QColor(original.color)
            self.canvas.objects.append(new_obj)
            self.set_selected_object(new_obj)
            self.mark_scene_as_modified()
            self.statusBar().showMessage(f"Pasted new object: {new_obj.obj_id}")

    def closeEvent(self, event):
        if self.maybe_save(): event.accept()
        else: event.ignore()

    def maybe_save(self):
        if not self.scene_modified: return True
        ret = QMessageBox.warning(self, "Application", "The scene has been modified.\nDo you want to save your changes?",
                                  QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if ret == QMessageBox.Save: return self.save_scene()
        return ret != QMessageBox.Cancel

    def mark_scene_as_modified(self):
        self.scene_modified = True

    def update_status_bar(self, text):
        self.statusBar().showMessage(text)

    def set_world_boundaries(self):
        current_rect = self.canvas.world_rect
        xmin_str, ok1 = QInputDialog.getText(self, "Set Boundaries", "Enter Min X:", text=str(current_rect.left()))
        if not ok1: return
        xmax_str, ok2 = QInputDialog.getText(self, "Set Boundaries", "Enter Max X:", text=str(current_rect.right()))
        if not ok2: return
        ymin_str, ok3 = QInputDialog.getText(self, "Set Boundaries", "Enter Min Y:", text=str(current_rect.top()))
        if not ok3: return
        ymax_str, ok4 = QInputDialog.getText(self, "Set Boundaries", "Enter Max Y:", text=str(current_rect.bottom()))
        if not ok4: return
        try:
            xmin, xmax, ymin, ymax = float(xmin_str), float(xmax_str), float(ymin_str), float(ymax_str)
            if xmin >= xmax or ymin >= ymax:
                QMessageBox.warning(self, "Invalid Input", "Min value must be less than Max value.")
                return
            self.canvas.world_rect = QRectF(xmin, ymin, xmax - xmin, ymax - ymin)
            self.canvas.update()
            self.mark_scene_as_modified()
        except ValueError:
            QMessageBox.warning(self, "Invalid Input", "Please enter valid numbers for boundaries.")

    def set_selected_object(self, obj):
        if self.canvas.selected_object: self.canvas.selected_object.selected = False
        self.canvas.selected_object = obj
        if self.canvas.selected_object: self.canvas.selected_object.selected = True
        is_selected = (obj is not None)
        self.rename_action.setEnabled(is_selected)
        self.delete_action.setEnabled(is_selected)
        self.color_action.setEnabled(is_selected)
        self.update_object_table()
        self.canvas.update()

    def new_scene(self):
        if self.maybe_save():
            self.canvas.clear_scene()
            self.scene_modified = False

    def load_scene(self):
        if not self.maybe_save():
            return
        
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "Load Scene", "", "JSON Files (*.json);;All Files (*)", options=options)
        if file_path:
            try:
                with open(file_path, 'r') as f:
                    scene_data = json.load(f)
                
                self.canvas.clear_scene()
                max_id = -1
                for item in scene_data:
                    obj = None
                    pos = QPointF(item["X"], item["Y"])
                    size = QPointF(item["DX"], item["DY"])
                    color = QColor(item.get("Color", "#7f7fff")) # Default color if not in file

                    if item["OBJ_TYPE"] == SHAPE_TYPE_DISK:
                        obj = Disk(pos.x(), pos.y(), size.x() / 2)
                    else:
                        obj = Rectangle(pos.x(), pos.y(), size.x(), size.y())
                    
                    if obj:
                        obj.obj_id = item["NAME"]
                        obj.color = color
                        self.canvas.objects.append(obj)
                        
                        # Update ID counter to avoid future collisions
                        match = re.search(r'\d+$', obj.obj_id)
                        if match:
                            max_id = max(max_id, int(match.group()))

                SceneObject._id_counter = max_id + 1
                self.scene_modified = False
                self.update_object_table()
                self.canvas.update()
                self.statusBar().showMessage(f"Scene loaded from {file_path}")

            except Exception as e:
                QMessageBox.critical(self, "Error", f"Could not load scene:\n{e}")

    def save_scene(self):
        scene_data = [obj.to_dict() for obj in self.canvas.objects]
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getSaveFileName(self, "Save Scene", "", "JSON Files (*.json);;All Files (*)", options=options)
        if file_path:
            with open(file_path, 'w') as f: json.dump(scene_data, f, indent=4)
            self.scene_modified = False
            return True
        return False

    def copy_export_text(self):
        clipboard = QApplication.clipboard()
        clipboard.setText(self.export_textbox.toPlainText())
        self.statusBar().showMessage("Export text copied to clipboard.")

    def parse_scene_from_text(self, text):
        """Safely parses scene data from a string using regex."""
        # pattern = re.compile(r'\("([^"]+)",\s*"([^"]+)",\s*\(([^)]+)\),\s*\(([^)]+)\)\)')
        # pattern = re.compile(r'^\s*(?!#)\("([^"]+)",\s*"([^"]+)",\s*\(([^)]+)\),\s*\(([^)]+)\)\)')
        pattern = re.compile(
            r'^\s*(?!#)\("([^"]+)",\s*"([^"]+)",\s*\(([^)]+)\),\s*\(([^)]+)\)\),?', 
            re.MULTILINE
        )

        matches = pattern.findall(text)
        
        parsed_objects = []
        try:
            for match in matches:
                name, obj_type, pos_str, size_str = match
                pos_vals = [float(p.strip()) for p in pos_str.split(',')]
                size_vals = [float(s.strip()) for s in size_str.split(',')]
                
                if len(pos_vals) != 2 or len(size_vals) != 2:
                    return None # Invalid tuple format

                parsed_objects.append({
                    "name": name,
                    "type": obj_type,
                    "pos": pos_vals,
                    "size": size_vals
                })
            return parsed_objects
        except (ValueError, IndexError):
            return None # Parsing failed

    def load_scene_from_text(self):
        """Loads the scene from the content of the export text box."""
        if not self.maybe_save():
            return

        text_content = self.export_textbox.toPlainText()
        parsed_data = self.parse_scene_from_text(text_content)

        if parsed_data is None:
            QMessageBox.warning(self, "Parsing Error", "The text format is invalid. Please check the syntax.")
            return

        self.canvas.clear_scene()
        max_id = -1
        try:
            for item in parsed_data:
                obj = None
                # Convert from display format back to internal format
                x, y_prime = item["pos"]
                y = y_prime
                dx_prime, dy_prime = item["size"]

                if item["type"].upper() == "DISK":
                    radius = dx_prime
                    obj = Disk(x, y, radius)
                elif item["type"].upper() in ["RECT", "SQUARE"]:
                    width, height = dx_prime * 2, dy_prime * 2
                    obj = Rectangle(x, y, width, height)
                
                if obj:
                    obj.obj_id = item["name"]
                    self.canvas.objects.append(obj)
                    match = re.search(r'\d+$', obj.obj_id)
                    if match:
                        max_id = max(max_id, int(match.group()))

            SceneObject._id_counter = max_id + 1
            self.scene_modified = False
            self.update_object_table()
            self.canvas.update()
            self.statusBar().showMessage("Scene loaded from text.")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not create objects from text:\n{e}")


    def reorder_objects(self, src_row, dest_row):
        if dest_row < 0: dest_row = len(self.canvas.objects)
        
        moved_object = self.canvas.objects.pop(src_row)
        
        if dest_row > src_row:
            dest_row -= 1
        
        self.canvas.objects.insert(dest_row, moved_object)
        
        self.canvas.update()
        self.mark_scene_as_modified()
        self.update_object_table()
        self.object_table.selectRow(dest_row)


    def delete_object(self):
        if self.canvas.selected_object:
            self.canvas.objects.remove(self.canvas.selected_object)
            self.set_selected_object(None)
            self.mark_scene_as_modified()

    def rename_object(self, obj_to_rename=None):
        target_obj = obj_to_rename or self.canvas.selected_object
        if not target_obj: return
        new_name, ok = QInputDialog.getText(self, "Rename Object", "Enter new ID:", text=target_obj.obj_id)
        if ok and new_name:
            if any(obj.obj_id == new_name for obj in self.canvas.objects if obj != target_obj): return
            target_obj.obj_id = new_name
            self.update_object_table()
            self.mark_scene_as_modified()

    def change_object_color(self):
        if not self.canvas.selected_object: return
        color = QColorDialog.getColor(self.canvas.selected_object.color, self)
        if color.isValid():
            self.canvas.selected_object.color = color
            self.update_object_table()
            self.canvas.update()
            self.mark_scene_as_modified()

    def update_export_text(self):
        if not self.canvas.objects:
            self.export_textbox.setText("[]")
            return

        lines = []
        for obj in self.canvas.objects:
            obj_type_str = "DISK" if isinstance(obj, Disk) else "RECT"
            # Apply Y-inversion and half-size for RECT for the text output
            pos_tuple_str = f"({obj.pos.x():.2f}, {obj.pos.y():.2f})"
            if isinstance(obj, Disk):
                size_tuple_str = f"({obj.size.x() / 2:.2f}, {obj.size.y() / 2:.2f})"
            else: # Rectangle
                size_tuple_str = f"({obj.size.x() / 2:.2f}, {obj.size.y() / 2:.2f})"
            
            line = f'    ("{obj.obj_id}", "{obj_type_str}", {pos_tuple_str}, {size_tuple_str})'
            lines.append(line)
        
        full_text = "[\n" + ",\n".join(lines) + "\n]"
        self.export_textbox.setText(full_text)

    def update_object_table(self):
        self.object_table.blockSignals(True)
        self.object_table.setRowCount(0)
        for i, obj in enumerate(self.canvas.objects):
            self.object_table.insertRow(i)
            self.object_table.setItem(i, 0, QTableWidgetItem(str(obj.obj_id)))
            self.object_table.setItem(i, 1, QTableWidgetItem("Disk" if obj.obj_type == SHAPE_TYPE_DISK else "Rectangle"))
            self.object_table.setItem(i, 2, QTableWidgetItem(f"{obj.pos.x():.2f}"))
            # Display inverted Y and half-sizes for RECT
            self.object_table.setItem(i, 3, QTableWidgetItem(f"{obj.pos.y():.2f}"))
            if isinstance(obj, Rectangle):
                self.object_table.setItem(i, 4, QTableWidgetItem(f"{obj.size.x() / 2:.2f}"))
                self.object_table.setItem(i, 5, QTableWidgetItem(f"{obj.size.y() / 2:.2f}"))
            else: # Disk shows radius
                self.object_table.setItem(i, 4, QTableWidgetItem(f"{obj.size.x() / 2:.2f}"))
                self.object_table.setItem(i, 5, QTableWidgetItem(f"{obj.size.y() / 2:.2f}"))

            color_item = QTableWidgetItem(obj.color.name())
            color_item.setBackground(obj.color)
            self.object_table.setItem(i, 6, color_item)
            if obj.selected: self.object_table.selectRow(i)
        self.object_table.blockSignals(False)
        self.update_export_text()

    def sync_selection_from_table(self):
        selected_rows = {item.row() for item in self.object_table.selectedItems()}
        if not selected_rows:
            self.set_selected_object(None)
            return
        obj = self.canvas.objects[list(selected_rows)[0]]
        self.set_selected_object(obj)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = EditorWindow()
    window.show()
    sys.exit(app.exec_())
