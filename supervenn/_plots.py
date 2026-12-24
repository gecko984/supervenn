# -*- coding: utf-8 -*-
"""
Routines for plotting multiple sets.
"""

import warnings
from collections.abc import Callable, Iterable, Sequence
from functools import partial
from typing import Any, Generic, Literal, TypeAlias, TypedDict, Unpack, cast

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from supervenn._algorithms import (
    DEFAULT_MAX_BRUTEFORCE_SIZE,
    DEFAULT_NOISE_PROB,
    DEFAULT_SEEDS,
    ChunksOrdering,
    Element,
    SetsOrdering,
    _warn_about_deprecated_ordering_arguments,
    break_into_chunks,
    get_chunks_and_composition_array,
    get_permutations,
)

DEFAULT_FONTSIZE = 12

SidePlots: TypeAlias = bool | Literal["top", "right"]
Widths: TypeAlias = Sequence[float] | NDArray[Any]


class _SupervennKwargs(TypedDict, total=False):
    row_heights: Widths | None
    row_annotations_y: float
    col_annotations_area_height: float
    col_annotations_ys_count: int
    rotate_col_annotations: bool
    color_by: Literal["row", "column"]
    bar_height: float
    bar_alpha: float
    bar_align: Literal["edge", "center"]
    color_cycle: Sequence[str] | None
    alternating_background: bool
    fontsize: float


class SupervennPlot(Generic[Element]):
    """
    Attributes
    ----------
    axes: `dict
        a dict containing all the plot's axes under descriptive keys: 'main', 'top_side_plot', 'right_side_plot',
        'unused' (the small empty square in the top right corner)
    figure: matplotlib.figure.Figure
        figure containing the plot.
    chunks: dict
        a dictionary allowing to get the contents of chunks. It has frozensets of key indices as keys and chunks
        as values.

    Methods
    -------
    get_chunk(set_indices)
        get a chunk by the indices of its defining sets without them to a frozenset first
   """

    def __init__(
        self,
        axes: dict[str, Axes],
        figure: Figure,
        chunks_dict: dict[frozenset[int], set[Element]],
    ) -> None:
        self.axes = axes
        self.figure = figure
        self.chunks = chunks_dict

    def get_chunk(self, set_indices: Iterable[int]) -> set[Element]:
        """
        Get the contents of a chunk defined by the sets indicated by sets_indices. Indices refer to the original sets
        order as it was passed to supervenn() function (any reordering of sets due to use of sets_ordering params is
        ignored).
        For example .get_chunk_by_set_indices([1,5]) will return the chunk containing all the items that are in
        sets[1] and sets[5], but not in any of the other sets.
        supervenn() function, the
        :param set_indices: iterable of integers, referring to positions in sets list, as passed into supervenn().
        :return: chunk with items, that are in each of the sets with indices from set_indices, but not in any of the
        other sets.
        """
        return self.chunks[frozenset(set_indices)]


def get_alternated_ys(ys_count: int, low: float, high: float) -> tuple[list[float], list[str]]:
    """
    A helper function generating y-positions for x-axis annotations, useful when some annotations positioned along the
    x axis are too crowded.
    :param ys_count: integer from 1 to 3.
    :param low: lower bound of the area designated for annotations
    :param high: higher bound for thr area designated for annotations.
    :return:
    """
    if ys_count not in [1, 2, 3]:
        raise ValueError('Argument ys_count should be 1, 2 or 3.')
    if ys_count == 1:
        coefs = [0.5]
        vas = ['center']
    elif ys_count == 2:
        coefs = [0.15, 0.85]
        vas = ['bottom', 'top']
    else:
        coefs = [0.15, 0.5, 0.85]
        vas = ['bottom', 'center', 'top']

    ys = [low + coef * (high - low) for coef in coefs]

    return ys, vas


def plot_binary_array(
    arr: NDArray[Any],
    ax: Axes | None = None,
    col_widths: Widths | None = None,
    row_heights: Widths | None = None,
    min_width_for_annotation: float = 1,
    row_annotations: Iterable[Any] | None = None,
    row_annotations_y: float = 0.5,
    col_annotations: Iterable[Any] | None = None,
    col_annotations_area_height: float = 0.75,
    col_annotations_ys_count: int = 1,
    rotate_col_annotations: bool = False,
    color_by: Literal["row", "column"] = "row",
    bar_height: float = 1,
    bar_alpha: float = 0.6,
    bar_align: Literal["edge", "center"] = "edge",
    color_cycle: Sequence[str] | None = None,
    alternating_background: bool = True,
    fontsize: float = DEFAULT_FONTSIZE,
) -> None:
    """
    Visualize a binary array as a grid with variable sized columns and rows, where cells with 1 are filled using bars
    and cells with 0 are blank.
    :param arr: numpy.array of zeros and ones
    :param ax: axis to plot into (current axis by default)
    :param col_widths: widths for grid columns, must have len equal to arr.shape[1]
    :param row_heights: heights for grid rows, must have len equal to arr.shape[0]
    :param min_width_for_annotation: don't annotate column with its size if size is less than this value (default 1)
    :param row_annotations: annotations for each row, plotted in the middle of the row
    :param row_annotations_y: a number in (0, 1), position for row annotations in the row. Default 0.5 - center of row.
    :param col_annotations: annotations for columns, plotted in the bottom, below the x axis.
    :param col_annotations_area_height: height of area for column annotations in inches, 1 by default
    :param col_annotations_ys_count: 1 (default), 2, or 3 - use to reduce clutter in column annotations area
    :param rotate_col_annotations: True / False
    :param color_by: 'row' (default) or 'column'. If 'row', all cells in same row are same color, etc.
    :param bar_height: height of cell fill as a fraction of row height, a number in (0, 1).
    :param bar_alpha: alpha for cell fills.
    :param bar_align: vertical alignment of bars, 'edge' (defaulr) or 'center'. Only matters when bar_height < 1.
    :param color_cycle: a list of colors, given as names of matplotlib named colors, or hex codes (e.g. '#1f77b4')
    :param alternating_background: True (default) / False - give avery second row a slight grey tint
    :param fontsize: font size for annotations (default {}).
    """.format(DEFAULT_FONTSIZE)
    if row_heights is None:
        row_heights = [1] * arr.shape[0]

    if col_widths is None:
        col_widths = [1] * arr.shape[1]

    if len(row_heights) != arr.shape[0]:
        raise ValueError('len(row_heights) doesnt match number of rows of array')

    if len(col_widths) != arr.shape[1]:
        raise ValueError('len(col_widths) doesnt match number of columns of array')

    allowed_argument_values: dict[str, Sequence[object]] = {
        'bar_align': ['center', 'edge'],
        'color_by': ['row', 'column'],
        'col_annotations_ys_count': [1, 2, 3],
    }

    for argument_name, allowed_values in allowed_argument_values.items():
        if locals()[argument_name] not in allowed_values:
            raise ValueError('Argument {} should be one of {}'.format(argument_name, allowed_values))

    if not 0 <= row_annotations_y <= 1:
        raise ValueError('row_annotations_y should be a number between 0 and 1')

    if color_cycle is None:
        color_cycle = cast(Sequence[str], plt.rcParams['axes.prop_cycle'].by_key()['color'])

    grid_xs = np.insert(np.cumsum(col_widths), 0, 0)[:-1]
    grid_ys = np.insert(np.cumsum(row_heights), 0, 0)[:-1]

    if ax is not None:
        plt.sca(ax)

    # BARS
    for row_index, (row, grid_y, row_height) in enumerate(zip(arr, grid_ys, row_heights)):

        bar_y = grid_y + 0.5 * row_height if bar_align == 'center' else grid_y

        # alternating background
        if alternating_background and row_index % 2:
            plt.barh(y=bar_y, left=0, width=sum(col_widths), height=bar_height * row_height, align=bar_align,
                     color='grey', alpha=0.15)

        for col_index, (is_filled, grid_x, col_width) in enumerate(zip(row, grid_xs, col_widths)):
            if is_filled:
                color_index = row_index if color_by == 'row' else col_index
                color = color_cycle[color_index % len(color_cycle)]
                plt.barh(y=bar_y, left=grid_x, width=col_width, height=bar_height * row_height, align=bar_align,
                         color=color, alpha=bar_alpha)

    # ROW ANNOTATIONS
    if row_annotations is not None:
        for row_index, (grid_y, row_height, annotation) in enumerate(zip(grid_ys, row_heights, row_annotations)):
            annot_y = grid_y + row_annotations_y * row_height
            plt.annotate(str(annotation), xy=(0.5 * sum(col_widths), annot_y),
                         ha='center', va='center', fontsize=fontsize)

    # COL ANNOTATIONS
    min_y = 0
    if col_annotations is not None:

        min_y = - 1.0 * col_annotations_area_height / plt.gcf().get_size_inches()[1] * arr.shape[0]
        plt.axhline(0, c='k')

        annot_ys, vas = get_alternated_ys(col_annotations_ys_count, min_y, 0)

        for col_index, (grid_x, col_width, annotation) in enumerate(zip(grid_xs, col_widths, col_annotations)):
            annot_y = annot_ys[col_index % len(annot_ys)]
            if col_width >= min_width_for_annotation:
                plt.annotate(str(annotation), xy=(grid_x + col_width * 0.5, annot_y),
                             ha='center', va=vas[col_index % len(vas)], fontsize=fontsize,
                             rotation=90 * rotate_col_annotations)

    plt.xlim(0, sum(col_widths))
    plt.ylim(min_y, sum(row_heights))
    plt.xticks(grid_xs, [])
    plt.yticks(grid_ys, [])
    plt.grid(True)


def side_plot(
    values: Widths,
    widths: Widths,
    orient: Literal["h", "horizontal", "v", "vertical"],
    fontsize: float = DEFAULT_FONTSIZE,
    min_width_for_annotation: float = 1,
    rotate_annotations: bool = False,
    color: str = "tab:gray",
) -> None:
    """
    Barplot with multiple bars of variable width right next to each other, with an option to rotate the plot 90 degrees.
    :param values: the values to be plotted.
    :param widths: Widths of bars
    :param orient: 'h' / 'horizontal' (default) or 'v' / 'vertical'
    :param fontsize: font size for annotations
    :param min_width_for_annotation: for horizontal plot, don't annotate bars of widths less than this value (to avoid
    clutter. Default 1 - annotate all.)
    :param rotate_annotations: True/False, whether to print annotations vertically instead of horizontally
    :param color: color of bars, default 'tab:gray'
    """
    bar_edges = np.insert(np.cumsum(widths), 0, 0)
    annotation_positions = [0.5 * (begin + end) for begin, end in zip(bar_edges[:-1], bar_edges[1:])]
    max_value = max(values)
    ticks: Callable[..., Any]
    lim: Callable[..., Any]
    if orient in ['h', 'horizontal']:
        horizontal = True
        plt.bar(x=bar_edges[:-1], height=values, width=widths, align='edge', alpha=0.5, color=color)
        ticks = plt.xticks
        lim = plt.ylim
    elif orient in ['v', 'vertical']:
        horizontal = False
        plt.barh(y=bar_edges[:-1], width=values, height=widths, align='edge', alpha=0.5, color=color)
        ticks = plt.yticks
        lim = plt.xlim
    else:
        raise ValueError('Unknown orient: {} (should be "h" or "v")'.format(orient))

    for i, (annotation_position, value, width) in enumerate(zip(annotation_positions, values, widths)):
        if width < min_width_for_annotation and horizontal:
            continue
        x, y = 0.5 * max_value, annotation_position
        if horizontal:
            x, y = y, x
        plt.annotate(cast(str, value), xy=(x, y), ha='center', va='center',
                     rotation=rotate_annotations * 90, fontsize=fontsize)

    ticks(bar_edges, [])
    lim(0, max(values))
    plt.grid(True)


def get_widths_balancer(widths: Widths, minmax_ratio: float = 0.02) -> Callable[[float], float]:
    """
    Given a list of positive numbers, find a linear function, such that when applied to the numbers, the maximum value
    remains the same, and the minimum value is minmax_ratio times the maximum value.
    :param widths: list of numbers
    :param minmax_ratio: the desired max / min ratio in the transformed list.
    :return: a linear function with one float argument that has the above property
    """
    if not 0 <= minmax_ratio <= 1:
        raise ValueError('minmax_ratio must be between 0 and 1')
    max_width = max(widths)
    min_width = min(widths)
    if 1.0 * min_width / max_width >= minmax_ratio:
        slope: float = 1
        intercept: float = 0
    else:
        slope = max_width * (1.0 - minmax_ratio) / (max_width - min_width)
        intercept = max_width * (max_width * minmax_ratio - min_width) / (max_width - min_width)

    def balancer(width: float) -> float:
        return slope * width + intercept

    return balancer


def remove_ticks(ax: Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])


def setup_axes(
    side_plots: SidePlots,
    figsize: tuple[float, float] | None = None,
    dpi: float | None = None,
    ax: Axes | None = None,
    side_plot_width: float = 1.5,
) -> dict[str, Axes]:
    """
    Set up axes for plot and return them in a dictionary. The dictionary may include the following keys:
    - 'main': always present
    - 'top_side_plot': present if side_plots = True, 'both' or 'top'
    - 'right_side_plot': present if side_plots = True, 'both' or 'right'
    - 'unused': present if side_plots = 'True' or 'both' (unused area in the top right corner)
    :param side_plots: True / False / 'top' / 'right'
    :param figsize: deprecated, will be removed in future versions
    :param dpi: deprecated, will be removed in future versions
    :param ax: optional encasing axis to plot into, default None - plot into current axis.
    :param side_plot_width: side plots width in inches, default 1.5
    :return: dict with string as keys and axes as values, as described above.
    """

    if side_plots not in (True, False, 'top', 'right'):
        raise ValueError('Incorrect value for side_plots: {}'.format(side_plots))

    # Define and optionally create the encasing axis for plot according to arguments
    axes: dict[str, Axes]
    if ax is None:
        if figsize is not None or dpi is not None:
            plt.figure(figsize=figsize, dpi=dpi)
        supervenn_ax = plt.gca()
    else:
        supervenn_ax = ax

    # if no side plots, there is only one axis
    if not side_plots:
        axes = {'main': supervenn_ax}

    # if side plots are used, break encasing axis into four smaller axis using matplotlib magic and store them in a dict
    else:
        figure = cast(Figure, supervenn_ax.get_figure())
        bbox = supervenn_ax.get_window_extent().transformed(figure.dpi_scale_trans.inverted())
        plot_width, plot_height = bbox.width, bbox.height
        width_ratios = [plot_width - side_plot_width, side_plot_width]
        height_ratios = [side_plot_width, plot_height - side_plot_width]
        fig = figure
        get_gridspec = partial(gridspec.GridSpecFromSubplotSpec,
                               subplot_spec=cast(Any, supervenn_ax.get_subplotspec()),
                               hspace=0, wspace=0)

        if side_plots == True:  # noqa: E712

            gs = get_gridspec(2, 2, height_ratios=height_ratios, width_ratios=width_ratios)

            axes = {
                'main': fig.add_subplot(gs[1, 0]),
                'top_side_plot': fig.add_subplot(gs[0, 0]),
                'unused': fig.add_subplot(gs[0, 1]),
                'right_side_plot': fig.add_subplot(gs[1, 1])
            }

        elif side_plots == 'top':
            gs = get_gridspec(2, 1, height_ratios=height_ratios)
            axes = {
                'main': fig.add_subplot(gs[1, 0]),
                'top_side_plot': fig.add_subplot(gs[0, 0])
            }

        elif side_plots == 'right':
            gs = get_gridspec(1, 2, width_ratios=width_ratios)
            axes = {
                'main': fig.add_subplot(gs[0, 0]),
                'right_side_plot': fig.add_subplot(gs[0, 1])
            }

    # Remove tick from every axis, and set ticks length to 0 (we'll add ticks to the side plots manually later)
    for ax in axes.values():
        remove_ticks(ax)
        ax.tick_params(which='major', length=0)
    remove_ticks(supervenn_ax)  # if side plots are used, supervenn_ax isn't included in axes dict

    return axes


def supervenn(
    sets: Sequence[set[Element]],
    set_annotations: Sequence[Any] | None = None,
    figsize: tuple[float, float] | None = None,
    side_plots: SidePlots = True,
    chunks_ordering: ChunksOrdering = "minimize gaps",
    sets_ordering: SetsOrdering = None,
    reverse_chunks_order: bool = True,
    reverse_sets_order: bool = True,
    max_bruteforce_size: int = DEFAULT_MAX_BRUTEFORCE_SIZE,
    seeds: int = DEFAULT_SEEDS,
    noise_prob: float = DEFAULT_NOISE_PROB,
    side_plot_width: float = 1,
    min_width_for_annotation: float = 1,
    widths_minmax_ratio: float | None = None,
    side_plot_color: str = "gray",
    dpi: float | None = None,
    ax: Axes | None = None,
    **kw: Unpack[_SupervennKwargs],
) -> SupervennPlot[Element]:
    """
    Plot a diagram visualizing relationship of multiple sets.
    :param sets: list of sets
    :param set_annotations: list of annotations for the sets
    :param figsize: figure size
    :param side_plots: True / False: add small barplots on top and on the right. On top, for each chunk it is shown,
    how many sets does this chunk lie inslde. On the right, set sizes are shown.
    :param chunks_ordering: method of ordering the chunks (columns of the grid)
        - 'minimize gaps' (default): use a smart algorithm to find an order of columns giving fewer gaps in each row,
            making the plot as readable as possible.
        - 'size': bigger chunks go first (or last if reverse_chunks_order=False)
        - 'occurence': chunks that are in most sets go first (or last if reverse_chunks_order=False)
        - 'random': randomly shuffle the columns
    :param sets_ordering: method of ordering the sets (rows of the grid)
        - None (default): keep the order as it is passed
        - 'minimize gaps': use a smart algorithm to find an order of rows giving fewer gaps in each column
        - 'size': bigger sets go first (or last if reverse_sets_order = False)
        - 'chunk count': sets that contain most chunks go first (or last if reverse_sets_order = False)
        - 'random': randomly shuffle
    :param reverse_chunks_order: True (default) / False when chunks_ordering is "size" or "occurence",
        chunks with bigger corresponding property go first if reverse_chunks_order=True, smaller go first if False.
    :param reverse_sets_order: True / False, works the same way as reverse_chunks_order
    :param max_bruteforce_size: maximal number of items for which bruteforce method is applied to find permutation
    :param seeds: deprecated and ignored; the "minimize gaps" ordering is now deterministic
    :param noise_prob: deprecated and ignored; the "minimize gaps" ordering is now deterministic
    :param side_plot_width: width of side plots in inches (default 1.5)
    :param side_plot_color: color of bars in side plots, default 'gray'
    :param dpi: figure DPI
    :param ax: axis to plot into. If ax is specified, figsize and dpi will be ignored.
    :param min_width_for_annotation: for horizontal plot, don't annotate bars of widths less than this value (to avoid
    clutter)
    :param widths_minmax_ratio: desired max/min ratio of displayed chunk widths, default None (show actual widths)
    :param rotate_col_annotations: True / False, whether to print annotations vertically
    :param fontsize: font size for all text elements
    :param row_annotations_y: a number in (0, 1), position for row annotations in the row. Default 0.5 - center of row.
    :param col_annotations_area_height: height of area for column annotations in inches, 1 by default
    :param col_annotations_ys_count: 1 (default), 2, or 3 - use to reduce clutter in column annotations area
    :param color_by: 'row' (default) or 'column'. If 'row', all cells in same row are same color, etc.
    :param bar_height: height of cell fill as a fraction of row height, a number in (0, 1).
    :param bar_alpha: alpha for cell fills.
    :param bar_align: vertical alignment of bars, 'edge' (default) or 'center'. Only matters when bar_height < 1.
    :param color_cycle: a list of set colors, given as names of matplotlib named colors, or hex codes (e.g. '#1f77b4')
    :param alternating_background: True (default) / False - give avery second row a slight grey tint

    :return: SupervennPlot instance with attributes `axes`, `figure`, `chunks`
        and method `get_chunk(set_indices)`. See docstring to returned object.
    """

    if figsize is not None or dpi is not None:
        warnings.warn(
            'Parameters figsize and dpi of supervenn() are deprecated and will be removed in a future version.\n'
            'Instead of this:\n'
            '    supervenn(sets, figsize=(8, 5), dpi=90)'
            '\nPlease either do this:\n'
            '    plt.figure(figsize=(8, 5), dpi=90)\n'
            '    supervenn(sets)\n'
            'or plot into an existing axis by passing it as the ax argument:\n'
            '    supervenn(sets, ax=my_axis)\n'
        )

    axes = setup_axes(side_plots, figsize, dpi, ax, side_plot_width)

    if set_annotations is None:
        set_annotations = ['set_{}'.format(i) for i in range(len(sets))]

    chunks, composition_array = get_chunks_and_composition_array(sets)

    if chunks_ordering == "minimize gaps" or sets_ordering == "minimize gaps":
        _warn_about_deprecated_ordering_arguments(seeds, noise_prob, stacklevel=2)

    # Find permutations of rows and columns
    permutations_ = get_permutations(
        chunks,
        composition_array,
        chunks_ordering=chunks_ordering,
        sets_ordering=sets_ordering,
        reverse_chunks_order=reverse_chunks_order,
        reverse_sets_order=reverse_sets_order,
        max_bruteforce_size=max_bruteforce_size)

    # Apply permutations
    chunks = [chunks[i] for i in permutations_['chunks_ordering']]
    composition_array = composition_array[:, cast(Any, permutations_['chunks_ordering'])]
    composition_array = composition_array[cast(Any, permutations_['sets_ordering']), :]
    set_annotations = [set_annotations[i] for i in permutations_['sets_ordering']]

    # Main plot
    chunk_sizes = [len(chunk) for chunk in chunks]

    col_widths: Sequence[float]
    if widths_minmax_ratio is not None:
        widths_balancer = get_widths_balancer(chunk_sizes, widths_minmax_ratio)
        col_widths = [widths_balancer(chunk_size) for chunk_size in chunk_sizes]
        effective_min_width_for_annotation = widths_balancer(min_width_for_annotation)
    else:
        col_widths = chunk_sizes
        effective_min_width_for_annotation = min_width_for_annotation

    plot_binary_array(
        arr=composition_array,
        row_annotations=set_annotations,
        col_annotations=chunk_sizes,
        ax=axes['main'],
        col_widths=col_widths,
        min_width_for_annotation=effective_min_width_for_annotation,
        **kw)

    xlim = axes['main'].get_xlim()
    ylim = axes['main'].get_ylim()
    fontsize = kw.get('fontsize', DEFAULT_FONTSIZE)
    plt.xlabel('ITEMS', fontsize=fontsize)
    plt.ylabel('SETS', fontsize=fontsize)

    # Side plots

    if 'top_side_plot' in axes:
        plt.sca(axes['top_side_plot'])
        side_plot(composition_array.sum(0), col_widths, 'h',
                  min_width_for_annotation=effective_min_width_for_annotation,
                  rotate_annotations=kw.get('rotate_col_annotations', False), color=side_plot_color, fontsize=fontsize)
        plt.xlim(xlim)

    if 'right_side_plot' in axes:
        plt.sca(axes['right_side_plot'])
        side_plot([len(sets[i]) for i in permutations_['sets_ordering']], [1] * len(sets), 'v', color=side_plot_color,
                  fontsize=fontsize)
        plt.ylim(ylim)

    plt.sca(axes['main'])
    return SupervennPlot(axes, plt.gcf(), break_into_chunks(sets))  # todo: break_into_chunks is called twice, fix
