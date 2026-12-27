"""Put the native bar chart on slide 4. Usage: python chart.py deck.pptx"""
import sys
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import MSO_THEME_COLOR as T
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION, XL_TICK_MARK
from pptx.util import Inches, Pt
PLAIN, OURS = (9.68, 2.81, 8.57, 8.48), (7.91, 2.16, 6.75, 7.47)
deck = Presentation(sys.argv[1]); slide = deck.slides[3]
data = CategoryChartData(number_format="0.0"); data.categories = ["Urban", "Sparse", "Hilly", "Forest"]
data.add_series("Elevation model alone", PLAIN); data.add_series("DepthWizard (model S4)", OURS)
frame = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(.75), Inches(1.6), Inches(7.4), Inches(5), data)
frame.name = "Error in four landscapes"
frame._element.nvGraphicFramePr.cNvPr.set("descr", "Bars: error of the elevation model alone and of DepthWizard in four landscapes")
c = frame.chart
def ink(font, size, colour=T.BACKGROUND_2):
    font.size = Pt(size); font.bold = False; font.color.theme_color = colour
c.has_title = True; c.chart_title.include_in_layout = False
c.chart_title.text_frame.text = "Error against laser heights, RMSE in metres (lower is better)"
ink(c.chart_title.text_frame.paragraphs[0].runs[0].font, 16, T.BACKGROUND_1)
c.has_legend = True; c.legend.position = XL_LEGEND_POSITION.BOTTOM; c.legend.include_in_layout = False; ink(c.legend.font, 14)
c.value_axis.visible = False; c.value_axis.tick_label_position = XL_TICK_LABEL_POSITION.NONE; c.value_axis.major_tick_mark = XL_TICK_MARK.NONE; c.value_axis.format.line.fill.background(); c.value_axis.has_major_gridlines = False; c.value_axis.minimum_scale = 0; c.value_axis.maximum_scale = 10.6
c.category_axis.major_tick_mark = XL_TICK_MARK.NONE; ink(c.category_axis.tick_labels.font, 14)
c.category_axis.format.line.color.theme_color = T.ACCENT_2
plot = c.plots[0]; plot.gap_width = 60; plot.overlap = -5; plot.has_data_labels = True
d = plot.data_labels; d.number_format = "0.0"; d.number_format_is_linked = False; d.show_value = True
d.position = XL_LABEL_POSITION.OUTSIDE_END; ink(d.font, 14, T.BACKGROUND_1)
for s, colour in zip(plot.series, (T.ACCENT_2, T.ACCENT_1)):
    s.format.fill.solid(); s.format.fill.fore_color.theme_color = colour
deck.save(sys.argv[1])
