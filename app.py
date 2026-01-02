import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *

# Инициализация лога действий
user_log = []


class MplCanvas(FigureCanvas):
    """Matplotlib canvas для отображения графиков"""

    def __init__(self, parent=None, width=8, height=6, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)


class StatsTab(QWidget):
    """Первая вкладка - статистика по данным"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.df = None
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        # Заголовок
        title = QLabel("📊 Статистика по данным")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        layout.addWidget(title)

        # Информация о датасете
        self.info_label = QLabel("Данные не загружены")
        layout.addWidget(self.info_label)

        # Выбор таблицы (столбца)
        self.column_combo = QComboBox()
        self.column_combo.currentTextChanged.connect(self.show_column_stats)
        layout.addWidget(QLabel("Выберите столбец для анализа:"))
        layout.addWidget(self.column_combo)

        # Кнопки для переключения между статистикой и полным отчетом
        btn_layout = QHBoxLayout()

        self.stats_btn = QPushButton("Показать статистику по столбцу")
        self.stats_btn.clicked.connect(self.show_column_stats)
        self.stats_btn.setEnabled(False)
        btn_layout.addWidget(self.stats_btn)

        self.report_btn = QPushButton("Показать полный отчет")
        self.report_btn.clicked.connect(self.show_full_report)
        self.report_btn.setEnabled(False)
        btn_layout.addWidget(self.report_btn)

        layout.addLayout(btn_layout)

        # Текстовое поле для статистики и отчета
        self.stats_text = QTextEdit()
        self.stats_text.setReadOnly(True)
        self.stats_text.setFont(QFont("Courier", 10))
        layout.addWidget(self.stats_text)

        self.setLayout(layout)

    def update_data(self, df):
        """Обновить данные в виджете"""
        self.df = df
        if df is not None:
            self.info_label.setText(f"Загружено строк: {len(self.df)}, Столбцов: {len(self.df.columns)}")

            # Обновляем комбобокс
            self.column_combo.clear()
            self.column_combo.addItems(self.df.columns.tolist())

            # Активируем кнопки
            self.stats_btn.setEnabled(True)
            self.report_btn.setEnabled(True)

            # Показываем статистику по первому столбцу
            self.show_column_stats()
        else:
            self.info_label.setText("Данные не загружены")
            self.column_combo.clear()
            self.stats_btn.setEnabled(False)
            self.report_btn.setEnabled(False)
            self.stats_text.clear()

    def show_column_stats(self):
        if self.df is None or self.column_combo.count() == 0:
            return

        column = self.column_combo.currentText()
        if column in self.df.columns:
            add_to_log(f"Просмотр статистики для столбца: {column}")

            stats = self.df[column].describe()
            unique_count = self.df[column].nunique()
            null_count = self.df[column].isnull().sum()

            stats_text = f"СТАТИСТИКА ДЛЯ СТОЛБЦА: {column}\n"
            stats_text += "=" * 50 + "\n\n"

            # Основные статистики
            if self.df[column].dtype in ['int64', 'float64']:
                stats_text += f"Количество: {stats['count']:.0f}\n"
                stats_text += f"Среднее: {stats['mean']:.2f}\n"
                stats_text += f"Стандартное отклонение: {stats['std']:.2f}\n"
                stats_text += f"Минимум: {stats['min']:.2f}\n"
                stats_text += f"25-й перцентиль: {stats['25%']:.2f}\n"
                stats_text += f"Медиана: {stats['50%']:.2f}\n"
                stats_text += f"75-й перцентиль: {stats['75%']:.2f}\n"
                stats_text += f"Максимум: {stats['max']:.2f}\n"
            else:
                stats_text += f"Уникальных значений: {unique_count}\n"
                stats_text += f"Пропущенных значений: {null_count}\n"

                # Топ-5 самых частых значений
                top_values = self.df[column].value_counts().head()
                stats_text += "\nТоп-5 самых частых значений:\n"
                for val, count in top_values.items():
                    stats_text += f"  {val}: {count} ({count / len(self.df) * 100:.1f}%)\n"

            self.stats_text.setText(stats_text)

    def show_full_report(self):
        if self.df is None:
            return

        add_to_log("Просмотр полного отчета по данным")
        report = "ПОЛНЫЙ ОТЧЕТ ПО ДАННЫМ\n"
        report += "=" * 60 + "\n\n"

        report += f"Общая информация:\n"
        report += f"  Всего строк: {len(self.df)}\n"
        report += f"  Всего столбцов: {len(self.df.columns)}\n"
        report += f"  Столбцы: {', '.join(self.df.columns.tolist())}\n\n"

        report += "Информация о типах данных:\n"
        type_counts = self.df.dtypes.value_counts()
        for dtype, count in type_counts.items():
            cols = self.df.dtypes[self.df.dtypes == dtype].index.tolist()
            report += f"  {dtype}: {count} столбцов\n"
            for col in cols[:5]:  # Показываем только первые 5 столбцов каждого типа
                report += f"    - {col}\n"
            if len(cols) > 5:
                report += f"    ... и еще {len(cols) - 5} столбцов\n"

        report += "\nСтатистика по числовым столбцам:\n"
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            report += f"\n  {col}:\n"
            report += f"    Среднее: {self.df[col].mean():.2f}\n"
            report += f"    Медиана: {self.df[col].median():.2f}\n"
            report += f"    Стандартное отклонение: {self.df[col].std():.2f}\n"
            report += f"    Минимум/Максимум: {self.df[col].min():.2f} / {self.df[col].max():.2f}\n"
            report += f"    Пропущенных значений: {self.df[col].isnull().sum()}\n"

        self.stats_text.setText(report)


class CorrelationTab(QWidget):
    """Вторая вкладка - графики корреляции"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.df = None
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        # Заголовок
        title = QLabel("🔗 Корреляционный анализ числовых параметров")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        layout.addWidget(title)

        # Сообщение о необходимости загрузки данных
        self.placeholder_label = QLabel("Пожалуйста, загрузите данные для анализа")
        self.placeholder_label.setAlignment(Qt.AlignCenter)
        self.placeholder_label.setFont(QFont("Arial", 12))
        layout.addWidget(self.placeholder_label)

        # Выбор параметров (скрыто до загрузки данных)
        self.param_widget = QWidget()
        param_layout = QVBoxLayout()

        param_select_layout = QHBoxLayout()

        self.x_combo = QComboBox()
        self.y_combo = QComboBox()

        param_select_layout.addWidget(QLabel("Параметр X:"))
        param_select_layout.addWidget(self.x_combo)
        param_select_layout.addWidget(QLabel("Параметр Y:"))
        param_select_layout.addWidget(self.y_combo)

        param_layout.addLayout(param_select_layout)

        # Кнопка построения графика
        self.plot_btn = QPushButton("Построить график корреляции")
        self.plot_btn.clicked.connect(self.plot_correlation)
        param_layout.addWidget(self.plot_btn)

        self.param_widget.setLayout(param_layout)
        self.param_widget.setVisible(False)
        layout.addWidget(self.param_widget)

        # Matplotlib canvas
        self.canvas = MplCanvas(self, width=10, height=6)
        self.canvas.setVisible(False)
        layout.addWidget(self.canvas)

        # Информация о корреляции
        self.corr_label = QLabel("")
        self.corr_label.setFont(QFont("Arial", 12))
        self.corr_label.setVisible(False)
        layout.addWidget(self.corr_label)

        self.setLayout(layout)

    def update_data(self, df):
        """Обновить данные в виджете"""
        self.df = df
        if df is not None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

            if len(numeric_cols) >= 2:
                self.placeholder_label.setVisible(False)
                self.param_widget.setVisible(True)
                self.canvas.setVisible(True)
                self.corr_label.setVisible(True)

                self.x_combo.clear()
                self.y_combo.clear()

                self.x_combo.addItems(numeric_cols)
                self.y_combo.addItems(numeric_cols)

                if len(numeric_cols) > 1:
                    self.y_combo.setCurrentIndex(1)

                self.plot_correlation()
            else:
                self.placeholder_label.setText("Недостаточно числовых столбцов для анализа корреляции")
                self.placeholder_label.setVisible(True)
                self.param_widget.setVisible(False)
                self.canvas.setVisible(False)
                self.corr_label.setVisible(False)
        else:
            self.placeholder_label.setText("Пожалуйста, загрузите данные для анализа")
            self.placeholder_label.setVisible(True)
            self.param_widget.setVisible(False)
            self.canvas.setVisible(False)
            self.corr_label.setVisible(False)

    def plot_correlation(self):
        if self.df is None:
            return

        x_col = self.x_combo.currentText()
        y_col = self.y_combo.currentText()

        if x_col == y_col:
            QMessageBox.warning(self, "Ошибка", "Пожалуйста, выберите разные параметры!")
            return

        add_to_log(f"Построение графика корреляции: {x_col} vs {y_col}")

        # Очищаем предыдущий график
        self.canvas.axes.clear()

        try:
            # Строим scatter plot с линией регрессии
            sns.regplot(x=x_col, y=y_col, data=self.df, ax=self.canvas.axes,
                        scatter_kws={'alpha': 0.5, 's': 30}, line_kws={'color': 'darkgreen'})

            # Вычисляем корреляцию
            correlation = self.df[x_col].corr(self.df[y_col])

            # Настраиваем график
            self.canvas.axes.set_title(f'Корреляция: {x_col} vs {y_col}', fontsize=14, fontweight='bold')
            self.canvas.axes.set_xlabel(x_col, fontsize=12)
            self.canvas.axes.set_ylabel(y_col, fontsize=12)

            # Добавляем текст с корреляцией на график
            self.canvas.axes.text(0.05, 0.95, f'Коэффициент корреляции: {correlation:.3f}',
                                  transform=self.canvas.axes.transAxes,
                                  fontsize=12, verticalalignment='top',
                                  bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

            # Обновляем информацию о корреляции
            self.corr_label.setText(f"Коэффициент корреляции Пирсона между '{x_col}' и '{y_col}': {correlation:.3f}")

            if abs(correlation) > 0.7:
                self.corr_label.setText(self.corr_label.text() + " (сильная корреляция)")
            elif abs(correlation) > 0.3:
                self.corr_label.setText(self.corr_label.text() + " (умеренная корреляция)")
            else:
                self.corr_label.setText(self.corr_label.text() + " (слабая корреляция)")

            self.canvas.draw()
        except Exception as e:
            QMessageBox.warning(self, "Ошибка", f"Не удалось построить график: {str(e)}")


class HeatmapTab(QWidget):
    """Третья вкладка - тепловая карта"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.df = None
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        # Заголовок
        title = QLabel("🎨 Тепловая карта данных")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        layout.addWidget(title)

        # Сообщение о необходимости загрузки данных
        self.placeholder_label = QLabel("Пожалуйста, загрузите данные для анализа")
        self.placeholder_label.setAlignment(Qt.AlignCenter)
        self.placeholder_label.setFont(QFont("Arial", 12))
        layout.addWidget(self.placeholder_label)

        # Основные виджеты (скрыты до загрузки данных)
        self.main_widget = QWidget()
        main_layout = QVBoxLayout()

        # Описание
        desc = QLabel("Тепловая карта показывает интенсивность значений в данных. "
                      "Выберите числовые столбцы для визуализации:")
        desc.setWordWrap(True)
        main_layout.addWidget(desc)

        # Выбор столбцов для тепловой карты
        self.columns_list = QListWidget()
        self.columns_list.setSelectionMode(QListWidget.MultiSelection)

        main_layout.addWidget(QLabel("Выберите столбцы для тепловой карты:"))
        main_layout.addWidget(self.columns_list)

        # Кнопки
        btn_layout = QHBoxLayout()

        self.plot_btn = QPushButton("Построить тепловую карту")
        self.plot_btn.clicked.connect(self.plot_heatmap)
        btn_layout.addWidget(self.plot_btn)

        self.select_all_btn = QPushButton("Выбрать все")
        self.select_all_btn.clicked.connect(self.select_all_columns)
        btn_layout.addWidget(self.select_all_btn)

        self.clear_all_btn = QPushButton("Снять выделение")
        self.clear_all_btn.clicked.connect(self.clear_all_columns)
        btn_layout.addWidget(self.clear_all_btn)

        main_layout.addLayout(btn_layout)

        # Matplotlib canvas
        self.canvas = MplCanvas(self, width=10, height=8)
        main_layout.addWidget(self.canvas)

        self.main_widget.setLayout(main_layout)
        self.main_widget.setVisible(False)
        layout.addWidget(self.main_widget)

        self.setLayout(layout)

    def update_data(self, df):
        """Обновить данные в виджете"""
        self.df = df
        if df is not None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

            if len(numeric_cols) >= 2:
                self.placeholder_label.setVisible(False)
                self.main_widget.setVisible(True)

                self.columns_list.clear()
                for col in numeric_cols:
                    self.columns_list.addItem(col)

                # Выделяем первые 5 столбцов по умолчанию
                for i in range(min(5, len(numeric_cols))):
                    self.columns_list.item(i).setSelected(True)

                # Построить тепловую карту по умолчанию
                self.plot_heatmap()
            else:
                self.placeholder_label.setText("Недостаточно числовых столбцов для тепловой карты")
                self.placeholder_label.setVisible(True)
                self.main_widget.setVisible(False)
        else:
            self.placeholder_label.setText("Пожалуйста, загрузите данные для анализа")
            self.placeholder_label.setVisible(True)
            self.main_widget.setVisible(False)

    def select_all_columns(self):
        for i in range(self.columns_list.count()):
            self.columns_list.item(i).setSelected(True)

    def clear_all_columns(self):
        for i in range(self.columns_list.count()):
            self.columns_list.item(i).setSelected(False)

    def plot_heatmap(self):
        if self.df is None:
            return

        selected_items = self.columns_list.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "Ошибка", "Пожалуйста, выберите хотя бы один столбец!")
            return

        selected_cols = [item.text() for item in selected_items]
        add_to_log(f"Построение тепловой карты для столбцов: {', '.join(selected_cols)}")

        # Полностью очищаем фигуру и создаем новую
        self.canvas.fig.clf()
        self.canvas.axes = self.canvas.fig.add_subplot(111)

        try:
            # Выбираем подмножество данных
            heatmap_data = self.df[selected_cols]

            # Строим тепловую карту
            sns.heatmap(heatmap_data.corr(), annot=True, fmt='.2f',
                        cmap='coolwarm', center=0, square=True,
                        ax=self.canvas.axes, cbar_kws={'shrink': 0.8})

            self.canvas.axes.set_title('Тепловая карта корреляций', fontsize=16, fontweight='bold')
            self.canvas.draw()
        except Exception as e:
            QMessageBox.warning(self, "Ошибка", f"Не удалось построить тепловую карту: {str(e)}")


class LinePlotTab(QWidget):
    """Четвертая вкладка - линейные графики"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.df = None
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        # Заголовок
        title = QLabel("📉 Линейные графики")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        layout.addWidget(title)

        # Сообщение о необходимости загрузки данных
        self.placeholder_label = QLabel("Пожалуйста, загрузите данные для анализа")
        self.placeholder_label.setAlignment(Qt.AlignCenter)
        self.placeholder_label.setFont(QFont("Arial", 12))
        layout.addWidget(self.placeholder_label)

        # Основные виджеты (скрыты до загрузки данных)
        self.main_widget = QWidget()
        main_layout = QVBoxLayout()

        # Выбор столбца для построения графика
        main_layout.addWidget(QLabel("Выберите числовой столбец для построения линейного графика:"))

        self.column_combo = QComboBox()
        main_layout.addWidget(self.column_combo)

        # Опции графика
        options_layout = QHBoxLayout()

        self.smooth_checkbox = QCheckBox("Сглаживание (скользящее среднее)")
        self.smooth_checkbox.setChecked(False)
        options_layout.addWidget(self.smooth_checkbox)

        self.window_size = QSpinBox()
        self.window_size.setRange(3, 100)
        self.window_size.setValue(10)
        options_layout.addWidget(QLabel("Размер окна:"))
        options_layout.addWidget(self.window_size)

        main_layout.addLayout(options_layout)

        # Кнопка построения графика
        self.plot_btn = QPushButton("Построить линейный график")
        self.plot_btn.clicked.connect(self.plot_line_graph)
        main_layout.addWidget(self.plot_btn)

        # Matplotlib canvas
        self.canvas = MplCanvas(self, width=10, height=6)
        main_layout.addWidget(self.canvas)

        # Дополнительная информация
        self.info_label = QLabel("")
        main_layout.addWidget(self.info_label)

        self.main_widget.setLayout(main_layout)
        self.main_widget.setVisible(False)
        layout.addWidget(self.main_widget)

        self.setLayout(layout)

    def update_data(self, df):
        """Обновить данные в виджете"""
        self.df = df
        if df is not None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

            if len(numeric_cols) > 0:
                self.placeholder_label.setVisible(False)
                self.main_widget.setVisible(True)

                self.column_combo.clear()
                self.column_combo.addItems(numeric_cols)

                # Построить график по умолчанию
                self.plot_line_graph()
            else:
                self.placeholder_label.setText("Нет числовых столбцов для построения графиков")
                self.placeholder_label.setVisible(True)
                self.main_widget.setVisible(False)
        else:
            self.placeholder_label.setText("Пожалуйста, загрузите данные для анализа")
            self.placeholder_label.setVisible(True)
            self.main_widget.setVisible(False)

    def plot_line_graph(self):
        if self.df is None or self.column_combo.count() == 0:
            return

        column = self.column_combo.currentText()
        add_to_log(f"Построение линейного графика для столбца: {column}")

        # Очищаем предыдущий график
        self.canvas.axes.clear()

        try:
            # Получаем данные
            data = self.df[column].dropna()

            # Если есть временной столбец, используем его
            time_columns = ['Order Date', 'Ship Date', 'Date', 'order_date', 'ship_date']
            time_col = None
            for col in time_columns:
                if col in self.df.columns:
                    time_col = col
                    break

            if time_col and self.df[time_col].dtype == 'object':
                # Пытаемся преобразовать в datetime
                try:
                    self.df[time_col] = pd.to_datetime(self.df[time_col])
                    # Сортируем по времени
                    sorted_idx = self.df[time_col].sort_values().index
                    data = self.df.loc[sorted_idx, column].dropna()
                    x_data = self.df.loc[sorted_idx, time_col].dropna()

                    self.canvas.axes.plot(x_data, data, 'b-', alpha=0.8, label='Исходные данные', linewidth=1.5)

                    if self.smooth_checkbox.isChecked():
                        window = self.window_size.value()
                        smoothed = data.rolling(window=window, center=True).mean()
                        # Изменен цвет на оранжевый для лучшей контрастности
                        self.canvas.axes.plot(x_data, smoothed, color='orange', linewidth=2.5,
                                              label=f'Сглаженные (окно={window})')

                    self.canvas.axes.set_xlabel(time_col, fontsize=12)
                    self.canvas.axes.tick_params(axis='x', rotation=45)

                except:
                    # Если не удалось преобразовать в datetime, используем индекс
                    self.canvas.axes.plot(data.values, 'b-', alpha=0.8, label='Исходные данные', linewidth=1.5)

                    if self.smooth_checkbox.isChecked():
                        window = self.window_size.value()
                        smoothed = data.rolling(window=window, center=True).mean()
                        # Изменен цвет на оранжевый для лучшей контрастности
                        self.canvas.axes.plot(smoothed.values, color='orange', linewidth=2.5,
                                              label=f'Сглаженные (окно={window})')

                    self.canvas.axes.set_xlabel('Индекс', fontsize=12)
            else:
                # Используем индекс
                self.canvas.axes.plot(data.values, 'b-', alpha=0.8, label='Исходные данные', linewidth=1.5)

                if self.smooth_checkbox.isChecked():
                    window = self.window_size.value()
                    smoothed = data.rolling(window=window, center=True).mean()
                    # Изменен цвет на оранжевый для лучшей контрастности
                    self.canvas.axes.plot(smoothed.values, color='orange', linewidth=2.5,
                                          label=f'Сглаженные (окно={window})')

                self.canvas.axes.set_xlabel('Индекс', fontsize=12)

            # Настраиваем график
            self.canvas.axes.set_ylabel(column, fontsize=12)
            self.canvas.axes.set_title(f'Линейный график: {column}', fontsize=14, fontweight='bold')
            self.canvas.axes.grid(True, alpha=0.3)
            self.canvas.axes.legend()

            # Обновляем информацию
            self.info_label.setText(
                f"Столбец: {column}\n"
                f"Количество точек: {len(data)}\n"
                f"Среднее значение: {data.mean():.2f}\n"
                f"Стандартное отклонение: {data.std():.2f}"
            )

            self.canvas.draw()
        except Exception as e:
            QMessageBox.warning(self, "Ошибка", f"Не удалось построить график: {str(e)}")


class LogTab(QWidget):
    """Пятая вкладка - лог действий"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        # Заголовок
        title = QLabel("📋 Лог действий пользователя")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        layout.addWidget(title)

        # Описание
        desc = QLabel("Здесь отображаются все действия, выполненные в приложении:")
        layout.addWidget(desc)

        # Текстовое поле для лога
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setFont(QFont("Courier", 10))
        layout.addWidget(self.log_text)

        # Кнопки управления логом
        btn_layout = QHBoxLayout()

        self.clear_btn = QPushButton("Очистить лог")
        self.clear_btn.clicked.connect(self.clear_log)
        btn_layout.addWidget(self.clear_btn)

        self.save_btn = QPushButton("Сохранить лог в файл")
        self.save_btn.clicked.connect(self.save_log)
        btn_layout.addWidget(self.save_btn)

        self.refresh_btn = QPushButton("Обновить")
        self.refresh_btn.clicked.connect(self.refresh_log)
        btn_layout.addWidget(self.refresh_btn)

        layout.addLayout(btn_layout)

        self.setLayout(layout)
        self.refresh_log()

    def refresh_log(self):
        global user_log
        self.log_text.clear()
        if user_log:
            for entry in user_log:
                self.log_text.append(entry)
        else:
            self.log_text.append("Лог действий пуст.")

        # Прокручиваем вниз
        scrollbar = self.log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def clear_log(self):
        global user_log
        reply = QMessageBox.question(self, 'Подтверждение',
                                     'Вы уверены, что хотите очистить лог действий?',
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)

        if reply == QMessageBox.Yes:
            user_log.clear()
            add_to_log("Лог действий очищен")
            self.refresh_log()

    def save_log(self):
        if not user_log:
            QMessageBox.warning(self, "Предупреждение", "Лог действий пуст!")
            return

        file_path, _ = QFileDialog.getSaveFileName(self, "Сохранить лог",
                                                   "user_log.txt", "Text Files (*.txt)")

        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    for entry in user_log:
                        f.write(entry + '\n')

                add_to_log(f"Лог сохранен в файл: {file_path}")
                QMessageBox.information(self, "Успех", f"Лог успешно сохранен в {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Не удалось сохранить файл: {str(e)}")


def add_to_log(action):
    """Добавить запись в лог действий"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    user_log.append(f"{timestamp}: {action}")


def create_test_data():
    """Создание тестовых данных"""
    print("Создаем тестовые данные...")
    data = {
        'Order ID': [f'ORD-{i}' for i in range(1000)],
        'Order Date': pd.date_range('2023-01-01', periods=1000),
        'Ship Date': pd.date_range('2023-01-05', periods=1000),
        'Ship Mode': np.random.choice(['Standard', 'Express', 'First Class'], 1000),
        'Customer ID': [f'CUST-{i}' for i in range(1000)],
        'Customer Name': [f'Customer {i}' for i in range(1000)],
        'Segment': np.random.choice(['Consumer', 'Corporate', 'Home Office'], 1000),
        'Country': ['USA'] * 1000,
        'City': np.random.choice(['New York', 'Los Angeles', 'Chicago', 'Houston'], 1000),
        'State': np.random.choice(['CA', 'NY', 'TX', 'FL'], 1000),
        'Postal Code': np.random.randint(10000, 99999, 1000),
        'Region': np.random.choice(['East', 'West', 'Central', 'South'], 1000),
        'Product ID': [f'PROD-{i}' for i in range(1000)],
        'Category': np.random.choice(['Office Supplies', 'Furniture', 'Technology'], 1000),
        'Sub-Category': np.random.choice(['Chairs', 'Tables', 'Phones', 'Paper'], 1000),
        'Product Name': [f'Product {i}' for i in range(1000)],
        'Sales': np.random.uniform(10, 5000, 1000),
        'Quantity': np.random.randint(1, 20, 1000),
        'Discount': np.random.uniform(0, 0.5, 1000),
        'Profit': np.random.uniform(-100, 500, 1000)
    }
    return pd.DataFrame(data)


class MainWindow(QMainWindow):
    """Главное окно приложения"""

    def __init__(self):
        super().__init__()

        # Инициализируем лог
        add_to_log("Приложение запущено")

        # Инициализируем DataFrame
        self.df = None

        self.init_ui()

        # Попробовать загрузить Superstore.csv при запуске
        self.try_load_default_dataset()

    def init_ui(self):
        self.setWindowTitle("Superstore Data Visualization")
        self.setGeometry(100, 100, 1200, 800)

        # Устанавливаем иконку
        self.setWindowIcon(QIcon.fromTheme("document-open"))

        # Создаем вкладки
        self.tab_widget = QTabWidget()

        self.stats_tab = StatsTab()
        self.correlation_tab = CorrelationTab()
        self.heatmap_tab = HeatmapTab()
        self.lineplot_tab = LinePlotTab()
        self.log_tab = LogTab()

        self.tab_widget.addTab(self.stats_tab, "📊 Статистика")
        self.tab_widget.addTab(self.correlation_tab, "🔗 Корреляция")
        self.tab_widget.addTab(self.heatmap_tab, "🎨 Тепловая карта")
        self.tab_widget.addTab(self.lineplot_tab, "📉 Линейные графики")
        self.tab_widget.addTab(self.log_tab, "📋 Лог действий")

        # Связываем переключение вкладок с логированием
        self.tab_widget.currentChanged.connect(self.on_tab_changed)

        # Создаем центральный виджет
        central_widget = QWidget()
        central_layout = QVBoxLayout()
        central_layout.addWidget(self.tab_widget)
        central_widget.setLayout(central_layout)

        self.setCentralWidget(central_widget)

        # Создаем строку статуса
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Готово")

        # Добавляем меню
        self.create_menu()

    def create_menu(self):
        """Создание меню приложения"""
        menubar = self.menuBar()

        # Меню "Файл"
        file_menu = menubar.addMenu('Файл')

        # Пункт "Загрузить данные"
        load_action = QAction('Загрузить данные...', self)
        load_action.triggered.connect(self.load_data)
        file_menu.addAction(load_action)

        # Пункт "Загрузить тестовые данные"
        test_data_action = QAction('Загрузить тестовые данные', self)
        test_data_action.triggered.connect(self.load_test_data)
        file_menu.addAction(test_data_action)

        # Пункт "Экспорт данных"
        export_action = QAction('Экспорт данных...', self)
        export_action.triggered.connect(self.export_data)
        file_menu.addAction(export_action)

        file_menu.addSeparator()

        # Пункт "Выход"
        exit_action = QAction('Выход', self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # Меню "Помощь"
        help_menu = menubar.addMenu('Помощь')

        about_action = QAction('О программе', self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def try_load_default_dataset(self):
        """Попытка загрузить Superstore.csv при запуске"""
        if os.path.exists('Superstore.csv'):
            try:
                df = pd.read_csv('Superstore.csv', encoding='latin-1')
                self.update_data(df)
                add_to_log("Загружен файл Superstore.csv по умолчанию")
            except Exception as e:
                QMessageBox.warning(self, "Ошибка", f"Не удалось загрузить Superstore.csv: {str(e)}")
        else:
            self.status_bar.showMessage("Файл Superstore.csv не найден. Используйте меню Файл -> Загрузить данные")

    def load_data(self):
        """Загрузка данных из CSV файла"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Выберите файл данных",
            "", "CSV Files (*.csv);;All Files (*.*)"
        )

        if file_path:
            try:
                # Определяем кодировку файла
                encodings = ['utf-8', 'latin-1', 'cp1251', 'cp1252']
                df = None

                for encoding in encodings:
                    try:
                        df = pd.read_csv(file_path, encoding=encoding)
                        break
                    except UnicodeDecodeError:
                        continue

                if df is None:
                    QMessageBox.critical(self, "Ошибка", "Не удалось определить кодировку файла")
                    return

                self.update_data(df)
                add_to_log(f"Загружен файл: {os.path.basename(file_path)}")
                QMessageBox.information(self, "Успех", f"Файл успешно загружен: {os.path.basename(file_path)}")

            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Не удалось загрузить файл: {str(e)}")

    def load_test_data(self):
        """Загрузка тестовых данных"""
        df = create_test_data()
        self.update_data(df)
        add_to_log("Загружены тестовые данные")
        QMessageBox.information(self, "Успех", "Тестовые данные успешно загружены")

    def update_data(self, df):
        """Обновить данные во всех вкладках"""
        self.df = df

        # Обновляем все вкладки
        self.stats_tab.update_data(df)
        self.correlation_tab.update_data(df)
        self.heatmap_tab.update_data(df)
        self.lineplot_tab.update_data(df)

        # Обновляем статусную строку
        if df is not None:
            self.status_bar.showMessage(f"Готово. Загружено {len(df)} записей, {len(df.columns)} столбцов.")
        else:
            self.status_bar.showMessage("Данные не загружены")

    def export_data(self):
        """Экспорт данных в CSV"""
        if self.df is None:
            QMessageBox.warning(self, "Предупреждение", "Нет данных для экспорта!")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт данных",
            "data_export.csv", "CSV Files (*.csv)"
        )

        if file_path:
            try:
                self.df.to_csv(file_path, index=False, encoding='utf-8')
                add_to_log(f"Данные экспортированы в файл: {os.path.basename(file_path)}")
                QMessageBox.information(self, "Успех", f"Данные успешно экспортированы в {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Не удалось экспортировать данные: {str(e)}")

    def on_tab_changed(self, index):
        """Обработчик изменения вкладки"""
        tab_names = ["Статистика", "Корреляция", "Тепловая карта", "Линейные графики", "Лог действий"]
        if 0 <= index < len(tab_names):
            add_to_log(f"Переключение на вкладку: {tab_names[index]}")

    def show_about(self):
        """Показать информацию о программе"""
        about_text = """
        <h2>Superstore Data Visualization</h2>
        <p>Приложение для визуализации данных</p>
        <p>Версия 2.0</p>
        <p>Функционал:</p>
        <ul>
            <li>📊 Статистика по данным</li>
            <li>🔗 Анализ корреляций</li>
            <li>🎨 Тепловые карты</li>
            <li>📉 Линейные графики</li>
            <li>📋 Логирование действий</li>
            <li>📁 Загрузка данных через интерфейс</li>
        </ul>
        <p>Используемые библиотеки: PyQt5, pandas, matplotlib, seaborn</p>
        """

        QMessageBox.about(self, "О программе", about_text)

    def closeEvent(self, event):
        """Обработчик закрытия окна"""
        add_to_log("Приложение закрыто")
        event.accept()


def main():
    app = QApplication(sys.argv)

    # Устанавливаем стиль приложения
    app.setStyle('Fusion')

    # Создаем и показываем главное окно
    window = MainWindow()
    window.show()

    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
