import math
from pathlib import Path

import numpy
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

TOLERANCE = 1e-12
GRID_SIZE = 20000
ROOT_GAP = 1e-9


def point(value):
    return (float(value), float(value))


def add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def sub(a, b):
    return (a[0] - b[1], a[1] - b[0])


def mul(a, b):
    products = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return (min(products), max(products))


def scale(number, a):
    return mul(point(number), a)


def power(a, exponent):
    lower = a[0] ** exponent
    upper = a[1] ** exponent
    if exponent % 2 == 1:
        return (lower, upper)
    if a[0] <= 0.0 <= a[1]:
        return (0.0, max(lower, upper))
    return (min(lower, upper), max(lower, upper))


def repeated_product(a, exponent):
    result = a
    for _ in range(exponent - 1):
        result = mul(result, a)
    return result


def mignitude(a):
    return 0.0 if a[0] <= 0.0 <= a[1] else min(abs(a[0]), abs(a[1]))


def div(a, b):
    if b[0] <= 0.0 <= b[1]:
        raise ValueError(f"Деление на интервал, содержащий ноль: {format_interval(b)}.")
    return mul(a, (1.0 / b[1], 1.0 / b[0]))


def exp_interval(a):
    return (math.exp(a[0]), math.exp(a[1]))


def periodic_range(function, a, first_extremum):
    values = [function(a[0]), function(a[1])]
    first = math.ceil((a[0] - first_extremum) / math.pi)
    last = math.floor((a[1] - first_extremum) / math.pi)
    for k in range(first, last + 1):
        values.append(function(first_extremum + k * math.pi))
    return (min(values), max(values))


def sin_interval(a):
    return periodic_range(math.sin, a, math.pi / 2)


def cos_interval(a):
    return periodic_range(math.cos, a, 0.0)


def mid(a):
    return 0.5 * (a[0] + a[1])


def rad(a):
    return 0.5 * (a[1] - a[0])


def magnitude(a):
    return max(abs(a[0]), abs(a[1]))


def intersect(a, b):
    lower = max(a[0], b[0])
    upper = min(a[1], b[1])
    if lower > upper + TOLERANCE:
        raise ValueError(f"Пересечение пусто: {format_interval(a)} и {format_interval(b)}.")
    return (lower, max(lower, upper))


def hull(a, b):
    return (min(a[0], b[0]), max(a[1], b[1]))


def distance(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def contains(outer, inner):
    return outer[0] <= inner[0] + TOLERANCE and inner[1] <= outer[1] + TOLERANCE


def cut(value, lower, upper):
    return min(max(value, lower), upper)


def tree_variable(box, index):
    constants = [0.0] * len(box)
    constants[index] = 1.0
    return (box[index], constants)


def tree_constant(value, size):
    return (point(value), [0.0] * size)


def tree_add(a, b):
    return (add(a[0], b[0]), [x + y for x, y in zip(a[1], b[1])])


def tree_sub(a, b):
    return (sub(a[0], b[0]), [x + y for x, y in zip(a[1], b[1])])


def tree_scale(number, a):
    return (scale(number, a[0]), [abs(number) * x for x in a[1]])


def tree_mul(a, b):
    constants = [magnitude(a[0]) * y + x * magnitude(b[0]) for x, y in zip(a[1], b[1])]
    return (mul(a[0], b[0]), constants)


def tree_power(a, exponent):
    factor = exponent * magnitude(a[0]) ** (exponent - 1)
    return (power(a[0], exponent), [factor * x for x in a[1]])


def tree_div(a, b):
    value = div(a[0], b[0])
    constants = [(x + magnitude(value) * y) / mignitude(b[0]) for x, y in zip(a[1], b[1])]
    return (value, constants)


def tree_exp(a):
    factor = math.exp(a[0][1])
    return (exp_interval(a[0]), [factor * x for x in a[1]])


def tree_sin(a):
    factor = magnitude(cos_interval(a[0]))
    return (sin_interval(a[0]), [factor * x for x in a[1]])


def mean_value_form(center_value, gradient, box, center):
    result = point(center_value)
    for derivative, component, coordinate in zip(gradient, box, center):
        result = add(result, mul(derivative, sub(component, point(coordinate))))
    return result


def baumann_centers(gradient, box):
    lower_center = []
    upper_center = []
    for derivative, component in zip(gradient, box):
        if rad(derivative) > TOLERANCE:
            ratio = cut(mid(derivative) / rad(derivative), -1.0, 1.0)
        else:
            ratio = math.copysign(1.0, mid(derivative)) if abs(mid(derivative)) > TOLERANCE else 0.0
        lower_center.append(mid(component) - ratio * rad(component))
        upper_center.append(mid(component) + ratio * rad(component))
    return lower_center, upper_center


def bicentered_form(function, gradient, box):
    lower_center, upper_center = baumann_centers(gradient, box)
    lower_form = mean_value_form(function(*lower_center), gradient, box, lower_center)
    upper_form = mean_value_form(function(*upper_center), gradient, box, upper_center)
    return lower_center, upper_center, lower_form, upper_form, intersect(lower_form, upper_form)


def slope_form(center_value, slope, box, center):
    return add(point(center_value), mul(slope, sub(box, point(center))))


def bisect(function, left, right):
    left_value = function(left)
    for _ in range(200):
        middle = 0.5 * (left + right)
        middle_value = function(middle)
        if middle == left or middle == right:
            break
        if (middle_value < 0.0) == (left_value < 0.0):
            left, left_value = middle, middle_value
        else:
            right = middle
    return 0.5 * (left + right)


def bracketed_roots(function, box):
    grid = numpy.linspace(box[0], box[1], GRID_SIZE + 1)
    values = [function(x) for x in grid]
    roots = [float(x) for x, value in zip(grid, values) if value == 0.0]
    for left, right, left_value, right_value in zip(grid[:-1], grid[1:], values[:-1], values[1:]):
        if left_value * right_value < 0.0:
            roots.append(bisect(function, float(left), float(right)))
    return sorted(roots)


def critical_values(function, box, points):
    candidates = [box[0], box[1]] + [x for x in points if box[0] <= x <= box[1]]
    values = [function(x) for x in candidates]
    lowest = min(range(len(values)), key=values.__getitem__)
    highest = max(range(len(values)), key=values.__getitem__)
    return (values[lowest], values[highest]), candidates[lowest], candidates[highest]


def numeric_range(function, derivative, box):
    return critical_values(function, box, bracketed_roots(derivative, box))


def numeric_slope_interval(function, derivative, box, center):
    center_value = function(center)

    def numerator(x):
        return derivative(x) * (x - center) - function(x) + center_value

    candidates = [x for x in [box[0], box[1]] + bracketed_roots(numerator, box) if abs(x - center) > ROOT_GAP]
    values = [(function(x) - center_value) / (x - center) for x in candidates] + [derivative(center)]
    return (min(values), max(values))


def grid_range(function, box):
    values = function(numpy.linspace(box[0], box[1], 10 * GRID_SIZE + 1))
    return (float(values.min()), float(values.max()))


def estimate_row(name, estimate, exact):
    return {"name": name, "interval": estimate, "rad": rad(estimate), "distance": distance(estimate, exact), "encloses": contains(estimate, exact)}


def interval_centers(box):
    step = rad(box) / 2
    return [box[0], box[0] + step, mid(box), box[1] - step, box[1]]


def analyze_one_variable(function, box, exact, natural_forms, derivative, slope_function):
    rows = []
    lipschitz_rows = []
    for name, tree in natural_forms:
        rows.append(estimate_row(name, tree[0], exact))
        lipschitz_rows.append((name, rad(tree[0]), tree[1][0]))
    for center in interval_centers(box):
        rows.append(estimate_row(f"f_mv, c = {format_number(center)}", mean_value_form(function(center), [derivative], [box], [center]), exact))
    for center in interval_centers(box):
        slope = slope_function(box, center)
        rows.append(estimate_row(f"f_sl, c = {format_number(center)}", slope_form(function(center), slope, box, center), exact))
    lower_center, upper_center, lower_form, upper_form, bicentered = bicentered_form(function, [derivative], [box])
    rows.append(estimate_row(f"f_mv, c_low = {format_number(lower_center[0])}", lower_form, exact))
    rows.append(estimate_row(f"f_mv, c_up = {format_number(upper_center[0])}", upper_form, exact))
    rows.append(estimate_row("f_bic (Бауманн)", bicentered, exact))
    slope_lower = slope_form(function(lower_center[0]), slope_function(box, lower_center[0]), box, lower_center[0])
    slope_upper = slope_form(function(upper_center[0]), slope_function(box, upper_center[0]), box, upper_center[0])
    rows.append(estimate_row("f_sl(c_low) ∩ f_sl(c_up)", intersect(slope_lower, slope_upper), exact))
    slope_inside = all(contains(derivative, slope_function(box, center)) for center in interval_centers(box))
    return {
        "rows": rows,
        "lipschitz_rows": lipschitz_rows,
        "natural": natural_forms[0][1][0],
        "bicentered": bicentered,
        "derivative": derivative,
        "baumann": (lower_center[0], upper_center[0]),
        "slope_inside": slope_inside,
    }


def width_study(function, box, natural, derivative_range, exact_range, levels):
    rows = []
    for level in range(levels):
        radius = rad(box) / 2 ** level
        small = (mid(box) - radius, mid(box) + radius)
        exact = exact_range(small)
        derivative = derivative_range(small)
        center = mid(small)
        mean_value = mean_value_form(function(center), [derivative], [small], [center])
        bicentered = bicentered_form(function, [derivative], [small])[4]
        rows.append((radius, distance(natural(small)[0], exact), distance(mean_value, exact), distance(bicentered, exact)))
    return rows


def textbook_examples():
    distances = [
        distance((2.0, 3.0), (1.0, 5.0)),
        distance((1.0, 5.0), (-1.0, 8.0)),
        distance((2.0, 3.0), (-1.0, 8.0)),
    ]
    cube_product = repeated_product((-5.0, 1.0), 3)
    cube_function = power((-5.0, 1.0), 3)
    x_box = (-3.0, -1.0)
    y_box = (2.0, 4.0)
    natural = add(add(power(x_box, 2), x_box), y_box)
    natural_distance = distance(natural, (2.0, 10.0))

    def root_function(x, y):
        return x * x + math.sqrt(y)

    box = [(0.0, 2.0), (1.0, 4.0)]
    gradient = [scale(2.0, box[0]), (0.5 / math.sqrt(box[1][1]), 0.5 / math.sqrt(box[1][0]))]
    centers = [(0.0, 1.0), (0.0, 4.0), (2.0, 4.0)]
    forms = [mean_value_form(root_function(*center), gradient, box, center) for center in centers]
    bicentered = bicentered_form(root_function, gradient, box)
    checks = [
        ("dist([2,3],[1,5]), dist([1,5],[-1,8]), dist([2,3],[-1,8])", distances, [2.0, 3.0, 5.0]),
        ("[-5, 1]^3 повторным умножением", list(cube_product), [-125.0, 25.0]),
        ("x^2 + x + y на [-3,-1] x [2,4]: f♮ и dist", list(natural) + [natural_distance], [0.0, 12.0, 2.0]),
        ("x^2 + sqrt(y) на [0,2] x [1,4]: f_mv в (0,1), (0,4), (2,4)", [bound for form in forms for bound in form], [1.0, 10.5, 0.5, 10.0, -3.5, 6.0]),
        ("x^2 + sqrt(y) на [0,2] x [1,4]: f_bic", list(bicentered[4]), [1.0, 6.0]),
    ]
    return {
        "checks": [(name, values, expected, all(abs(v - e) <= TOLERANCE for v, e in zip(values, expected))) for name, values, expected in checks],
        "cube_function": cube_function,
        "baumann": bicentered[:2],
    }


def f1(x):
    return x ** 3 - 3 * x ** 2 + 2


def f1_natural(box):
    x = tree_variable([box], 0)
    return tree_add(tree_sub(tree_power(x, 3), tree_scale(3.0, tree_power(x, 2))), tree_constant(2.0, 1))


def f1_horner(box):
    x = tree_variable([box], 0)
    inner = tree_mul(tree_sub(x, tree_constant(3.0, 1)), x)
    return tree_add(tree_mul(inner, x), tree_constant(2.0, 1))


def f1_shifted(box):
    x = tree_variable([box], 0)
    shift = tree_sub(x, tree_constant(1.0, 1))
    return tree_mul(shift, tree_sub(tree_power(shift, 2), tree_constant(3.0, 1)))


def f1_derivative_interval(box):
    return sub(scale(3.0, power(sub(box, point(1.0)), 2)), point(3.0))


def f1_slope_interval(box, center):
    offset = (center - 3.0) / 2
    constant = center * center - 3.0 * center - offset * offset
    return add(power(add(box, point(offset)), 2), point(constant))


def solve_f1():
    box = (0.0, 3.0)
    roots = [root.real for root in numpy.roots([3.0, -6.0, 0.0]) if abs(root.imag) <= TOLERANCE]
    exact, argmin, argmax = critical_values(f1, box, roots)
    forms = [
        ("естественное x^3 - 3x^2 + 2", f1_natural(box)),
        ("Горнер ((x - 3)x)x + 2", f1_horner(box)),
        ("(x - 1)((x - 1)^2 - 3)", f1_shifted(box)),
    ]
    result = analyze_one_variable(f1, box, exact, forms, f1_derivative_interval(box), f1_slope_interval)
    result.update({"box": box, "roots": sorted(roots), "exact": exact, "argmin": argmin, "argmax": argmax})
    result["point_lipschitz"] = magnitude(result["derivative"])
    result["width"] = width_study(f1, box, f1_natural, f1_derivative_interval, lambda small: critical_values(f1, small, roots)[0], 5)
    return result


def f2(x):
    return (x ** 2 - 2) * numpy.exp(-x ** 2) + numpy.sin(x)


def f2_derivative(x):
    return 2 * x * (3 - x ** 2) * numpy.exp(-x ** 2) + numpy.cos(x)


def f2_second_derivative(x):
    return (4 * x ** 4 - 18 * x ** 2 + 6) * numpy.exp(-x ** 2) - numpy.sin(x)


def f2_natural(box, square):
    x = tree_variable([box], 0)
    x_squared = square(x)
    factor = tree_sub(x_squared, tree_constant(2.0, 1))
    return tree_add(tree_mul(factor, tree_exp(tree_scale(-1.0, x_squared))), tree_sin(x))


def f2_expanded(box):
    x = tree_variable([box], 0)
    gauss = tree_exp(tree_scale(-1.0, tree_power(x, 2)))
    terms = tree_sub(tree_mul(tree_power(x, 2), gauss), tree_scale(2.0, gauss))
    return tree_add(terms, tree_sin(x))


def f2_fraction(box):
    x = tree_variable([box], 0)
    x_squared = tree_power(x, 2)
    return tree_add(tree_div(tree_sub(x_squared, tree_constant(2.0, 1)), tree_exp(x_squared)), tree_sin(x))


def f2_derivative_natural(box):
    gauss = exp_interval(scale(-1.0, power(box, 2)))
    polynomial = mul(scale(2.0, box), sub(point(3.0), power(box, 2)))
    return add(mul(polynomial, gauss), cos_interval(box))


def solve_f2():
    box = (-2.0, 2.0)
    roots = bracketed_roots(f2_derivative, box)
    exact, argmin, argmax = critical_values(f2, box, roots)
    inflections = bracketed_roots(f2_second_derivative, box)
    derivative, _, _ = critical_values(f2_derivative, box, inflections)
    forms = [
        ("естественное (x^2-2)e^(-x^2)+sin x", f2_natural(box, lambda x: tree_power(x, 2))),
        ("то же, x^2 как X·X по (1.22)", f2_natural(box, lambda x: tree_mul(x, x))),
        ("x^2 e^(-x^2) - 2e^(-x^2) + sin x", f2_expanded(box)),
        ("(x^2 - 2)/e^(x^2) + sin x", f2_fraction(box)),
    ]

    def slope_function(slope_box, center):
        return numeric_slope_interval(f2, f2_derivative, slope_box, center)

    result = analyze_one_variable(f2, box, exact, forms, derivative, slope_function)
    natural_derivative = f2_derivative_natural(box)
    center = mid(box)
    result["rows"].append(estimate_row("f_mv, c = 0, f'♮(X)", mean_value_form(f2(center), [natural_derivative], [box], [center]), exact))
    result.update({"box": box, "roots": roots, "exact": exact, "argmin": argmin, "argmax": argmax})
    result.update({"inflections": inflections, "natural_derivative": natural_derivative, "point_lipschitz": magnitude(derivative)})
    result["grid_checks"] = [
        ("ran(f2, X)", exact, grid_range(f2, box)),
        ("ran(f2', X)", derivative, grid_range(f2_derivative, box)),
    ]
    xs = numpy.linspace(box[0], box[1], 10 * GRID_SIZE + 1)
    for slope_center in interval_centers(box):
        steps = xs - slope_center
        keep = numpy.abs(steps) > 1e-6
        slopes = (f2(xs[keep]) - f2(slope_center)) / steps[keep]
        result["grid_checks"].append((f"наклон, c = {format_number(slope_center)}", slope_function(box, slope_center), (float(slopes.min()), float(slopes.max()))))
    result["width"] = width_study(
        f2,
        box,
        lambda small: f2_natural(small, lambda x: tree_power(x, 2)),
        lambda small: numeric_range(f2_derivative, f2_second_derivative, small)[0],
        lambda small: numeric_range(f2, f2_derivative, small)[0],
        5,
    )
    return result


def f3(x, y):
    return x * numpy.exp(-x ** 2) + y ** 2 - x * y


def gauss_slope(x):
    return numpy.exp(-x ** 2) * (1 - 2 * x ** 2)


def gauss_slope_derivative(x):
    return numpy.exp(-x ** 2) * (4 * x ** 3 - 6 * x)


def f3_gauss_term(x):
    return tree_mul(x, tree_exp(tree_scale(-1.0, tree_power(x, 2))))


def f3_natural(box):
    x = tree_variable(box, 0)
    y = tree_variable(box, 1)
    return tree_sub(tree_add(f3_gauss_term(x), tree_power(y, 2)), tree_mul(x, y))


def f3_square(box):
    x = tree_variable(box, 0)
    y = tree_variable(box, 1)
    shifted = tree_power(tree_sub(y, tree_scale(0.5, x)), 2)
    return tree_sub(tree_add(f3_gauss_term(x), shifted), tree_scale(0.25, tree_power(x, 2)))


def f3_factor_x(box):
    x = tree_variable(box, 0)
    y = tree_variable(box, 1)
    inner = tree_sub(tree_exp(tree_scale(-1.0, tree_power(x, 2))), y)
    return tree_add(tree_mul(x, inner), tree_power(y, 2))


def f3_factor_y(box):
    x = tree_variable(box, 0)
    y = tree_variable(box, 1)
    return tree_add(f3_gauss_term(x), tree_mul(y, tree_sub(y, x)))


def f3_gradient_natural(box):
    gauss = exp_interval(scale(-1.0, power(box[0], 2)))
    partial_x = sub(mul(gauss, sub(point(1.0), scale(2.0, power(box[0], 2)))), box[1])
    partial_y = sub(scale(2.0, box[1]), box[0])
    return [partial_x, partial_y]


def f3_gradient_exact(box):
    gauss_range, _, _ = numeric_range(gauss_slope, gauss_slope_derivative, box[0])
    return [sub(gauss_range, box[1]), sub(scale(2.0, box[1]), box[0])]


def f3_exact_range(box):
    candidates = []
    for x in box[0]:
        values, low, high = numeric_range(lambda y: f3(x, y), lambda y: 2 * y - x, box[1])
        candidates += [(values[0], (x, low)), (values[1], (x, high))]
    for y in box[1]:
        values, low, high = numeric_range(lambda x: f3(x, y), lambda x: gauss_slope(x) - y, box[0])
        candidates += [(values[0], (low, y)), (values[1], (high, y))]
    stationary = []
    for x in bracketed_roots(lambda x: gauss_slope(x) - x / 2, box[0]):
        y = x / 2
        if box[1][0] <= y <= box[1][1]:
            hessian = 2 * gauss_slope_derivative(x) - 1
            stationary.append((x, y, f3(x, y), hessian))
            candidates.append((f3(x, y), (x, y)))
    lowest = min(candidates, key=lambda item: item[0])
    highest = max(candidates, key=lambda item: item[0])
    return (lowest[0], highest[0]), lowest[1], highest[1], stationary


def split_box(box, index):
    left = list(box)
    right = list(box)
    left[index] = (box[index][0], mid(box[index]))
    right[index] = (mid(box[index]), box[index][1])
    return left, right


def subdivision_study(box, exact, counts):
    rows = []
    for count in counts:
        x_edges = numpy.linspace(box[0][0], box[0][1], count + 1)
        y_edges = numpy.linspace(box[1][0], box[1][1], count + 1)
        result = None
        for i in range(count):
            for j in range(count):
                part = [(float(x_edges[i]), float(x_edges[i + 1])), (float(y_edges[j]), float(y_edges[j + 1]))]
                value = f3_natural(part)[0]
                result = value if result is None else hull(result, value)
        rows.append((count, result, distance(result, exact)))
    return rows


def solve_f3():
    box = [(-1.5, 1.5), (-1.0, 1.0)]
    exact, argmin, argmax, stationary = f3_exact_range(box)
    forms = [
        ("естественное x e^(-x^2) + y^2 - xy", f3_natural(box)),
        ("x e^(-x^2) + (y - x/2)^2 - x^2/4", f3_square(box)),
        ("x(e^(-x^2) - y) + y^2", f3_factor_x(box)),
        ("x e^(-x^2) + y(y - x)", f3_factor_y(box)),
    ]
    rows = [estimate_row(name, tree[0], exact) for name, tree in forms]
    combined = forms[0][1][0]
    for _, tree in forms[1:]:
        combined = intersect(combined, tree[0])
    rows.append(estimate_row("пересечение четырёх выражений", combined, exact))
    gradient = f3_gradient_exact(box)
    centers = [[mid(box[0]), mid(box[1])], [box[0][0], box[1][0]], [box[0][1], box[1][1]]]
    for center in centers:
        name = f"f_mv, c = ({format_number(center[0])}, {format_number(center[1])})"
        rows.append(estimate_row(name, mean_value_form(f3(*center), gradient, box, center), exact))
    lower_center, upper_center, lower_form, upper_form, bicentered = bicentered_form(f3, gradient, box)
    rows.append(estimate_row(f"f_mv, c_low = ({format_number(lower_center[0])}, {format_number(lower_center[1])})", lower_form, exact))
    rows.append(estimate_row(f"f_mv, c_up = ({format_number(upper_center[0])}, {format_number(upper_center[1])})", upper_form, exact))
    rows.append(estimate_row("f_bic (Бауманн)", bicentered, exact))
    natural_gradient = f3_gradient_natural(box)
    center = centers[0]
    rows.append(estimate_row("f_mv, c = mid X, градиент ♮", mean_value_form(f3(*center), natural_gradient, box, center), exact))
    splits = []
    for index, label in ((0, "по x"), (1, "по y")):
        left, right = split_box(box, index)
        left_value = f3_natural(left)[0]
        right_value = f3_natural(right)[0]
        splits.append((label, left, left_value, right, right_value))
        rows.append(estimate_row(f"оболочка, дробление {label}", hull(left_value, right_value), exact))
    quarter_hull = None
    for half in split_box(box, 0):
        for quarter in split_box(half, 1):
            value = f3_natural(quarter)[0]
            quarter_hull = value if quarter_hull is None else hull(quarter_hull, value)
    rows.append(estimate_row("оболочка, дробление по x и y", quarter_hull, exact))
    lipschitz = [magnitude(gradient[0]), magnitude(gradient[1])]
    lipschitz_rows = [(name, rad(tree[0]), tree[1]) for name, tree in forms]
    grid_x, grid_y = numpy.meshgrid(numpy.linspace(box[0][0], box[0][1], 3001), numpy.linspace(box[1][0], box[1][1], 2001))
    grid_values = f3(grid_x, grid_y)
    return {
        "box": box,
        "exact": exact,
        "argmin": argmin,
        "argmax": argmax,
        "stationary": stationary,
        "gradient": gradient,
        "natural_gradient": natural_gradient,
        "baumann": (lower_center, upper_center),
        "rows": rows,
        "splits": splits,
        "lipschitz": lipschitz,
        "lipschitz_rows": lipschitz_rows,
        "grid": (float(grid_values.min()), float(grid_values.max())),
        "subdivision": subdivision_study(box, exact, [1, 2, 4, 8, 16, 32, 64]),
    }


def format_number(value):
    text = f"{value:.6f}"
    return "0.000000" if text == "-0.000000" else text


def format_interval(a):
    return f"[{format_number(a[0])}, {format_number(a[1])}]"


def print_textbook_examples(result):
    print("Проверка операций на контрольных примерах")
    for name, values, expected, passed in result["checks"]:
        shown = ", ".join(format_number(value) for value in values)
        print(f"  {name}: {shown} — {'совпадает' if passed else 'НЕ совпадает'}")
    print(f"  [-5, 1]^3 как степенная функция: {format_interval(result['cube_function'])}")
    lower_center, upper_center = result["baumann"]
    print(f"  x^2 + sqrt(y), центры Бауманна: c_low = ({format_number(lower_center[0])}, {format_number(lower_center[1])}), c_up = ({format_number(upper_center[0])}, {format_number(upper_center[1])})")
    print(f"  Допуск сравнения: {TOLERANCE:g}")


def print_one_variable(title, result):
    print(title)
    box = result["box"]
    print(f"  X = {format_interval(box)}, критические точки: {', '.join(format_number(x) for x in result['roots'])}")
    print(f"  ran(f, X) = {format_interval(result['exact'])}, минимум при x = {format_number(result['argmin'])}, максимум при x = {format_number(result['argmax'])}")
    print(f"  f'(X) = {format_interval(result['derivative'])}")
    lower_center, upper_center = result["baumann"]
    print(f"  Центры Бауманна: c_low = {format_number(lower_center)}, c_up = {format_number(upper_center)}")
    print(f"  {'Оценка':<38}{'Интервал':<30}{'rad':>13}{'dist':>13}  ran внутри")
    for row in result["rows"]:
        print(f"  {row['name']:<38}{format_interval(row['interval']):<30}{format_number(row['rad']):>13}{format_number(row['distance']):>13}  {'да' if row['encloses'] else 'НЕТ'}")
    print(f"  Наклоны во всех центрах лежат в f'(X): {'да' if result['slope_inside'] else 'нет'}")
    point_lipschitz = result["point_lipschitz"]
    print(f"  Точечная константа Липшица L = sup|f'(x)| = {format_number(point_lipschitz)}, L rad X = {format_number(point_lipschitz * rad(box))}")
    print(f"  rad ran(f, X) = {format_number(rad(result['exact']))}")
    print(f"  {'Выражение':<38}{'rad F':>13}{'L♮':>13}{'L♮ rad X':>13}  rad F <= L rad X  rad F <= L♮ rad X")
    for name, radius, constant in result["lipschitz_rows"]:
        with_point = radius <= point_lipschitz * rad(box) + TOLERANCE
        with_tree = radius <= constant * rad(box) + TOLERANCE
        print(f"  {name:<38}{format_number(radius):>13}{format_number(constant):>13}{format_number(constant * rad(box)):>13}  {'да' if with_point else 'нет':<17}{'да' if with_tree else 'нет'}")
    print_width_study(result["width"])


def print_width_study(rows):
    print("  Сужение X вокруг середины: dist и отношение к предыдущей строке")
    print(f"  {'rad X':>10}{'естественное':>24}{'f_mv(mid X)':>24}{'f_bic':>24}")
    previous = None
    for row in rows:
        cells = []
        for index in range(1, 4):
            ratio = "" if previous is None or row[index] <= TOLERANCE else f" ({previous[index] / row[index]:.2f})"
            cells.append(f"{format_number(row[index])}{ratio}")
        print(f"  {format_number(row[0]):>10}{cells[0]:>24}{cells[1]:>24}{cells[2]:>24}")
        previous = row


def print_grid_checks(checks):
    print("  Сверка с плотной сеткой (сетка не должна выходить за найденный интервал):")
    for name, found, grid in checks:
        inside = found[0] <= grid[0] + 1e-9 and grid[1] <= found[1] + 1e-9
        gap = max(grid[0] - found[0], found[1] - grid[1])
        print(f"    {name}: {format_interval(found)}, сетка {format_interval(grid)}, {'внутри' if inside else 'ВЫХОДИТ'}, наибольший зазор {gap:.2e}")


def print_f2(result):
    print_one_variable("Функция f2(x) = (x^2 - 2)e^(-x^2) + sin x", result)
    print(f"  Точки перегиба: {', '.join(format_number(x) for x in result['inflections'])}")
    print(f"  f'♮(X) = {format_interval(result['natural_derivative'])}")
    print_grid_checks(result["grid_checks"])


def print_subdivision_study(rows):
    print("  Равномерное дробление на N x N подбрусов, оболочка естественных расширений")
    print(f"  {'N':>4}{'Оболочка':>28}{'dist':>12}{'N·dist':>12}")
    for count, value, gap in rows:
        print(f"  {count:>4}{format_interval(value):>28}{format_number(gap):>12}{format_number(count * gap):>12}")


def print_f3(result):
    box = result["box"]
    print("Функция f3(x, y) = x e^(-x^2) + y^2 - xy")
    print(f"  X = {format_interval(box[0])} x {format_interval(box[1])}")
    for x, y, value, hessian in result["stationary"]:
        kind = "седло" if hessian < 0 else "экстремум"
        print(f"  Стационарная точка внутри: ({format_number(x)}, {format_number(y)}), f3 = {format_number(value)}, det H = {format_number(hessian)} — {kind}")
    low, high = result["argmin"], result["argmax"]
    print(f"  ran(f3, X) = {format_interval(result['exact'])}, минимум в ({format_number(low[0])}, {format_number(low[1])}), максимум в ({format_number(high[0])}, {format_number(high[1])})")
    grid = result["grid"]
    inside = result["exact"][0] <= grid[0] + 1e-9 and grid[1] <= result["exact"][1] + 1e-9
    print(f"  Сверка с сеткой 3001 x 2001: {format_interval(grid)}, {'внутри' if inside else 'ВЫХОДИТ'}")
    gradient = result["gradient"]
    print(f"  df/dx(X) = {format_interval(gradient[0])}, df/dy(X) = {format_interval(gradient[1])}")
    natural_gradient = result["natural_gradient"]
    print(f"  Естественные расширения: df/dx = {format_interval(natural_gradient[0])}, df/dy = {format_interval(natural_gradient[1])}")
    lower_center, upper_center = result["baumann"]
    print(f"  Центры Бауманна: c_low = ({format_number(lower_center[0])}, {format_number(lower_center[1])}), c_up = ({format_number(upper_center[0])}, {format_number(upper_center[1])})")
    for label, left, left_value, right, right_value in result["splits"]:
        print(f"  Дробление {label}: {format_interval(left[0])} x {format_interval(left[1])} -> {format_interval(left_value)}; {format_interval(right[0])} x {format_interval(right[1])} -> {format_interval(right_value)}")
    print(f"  {'Оценка':<46}{'Интервал':<26}{'rad':>11}{'dist':>11}  ran внутри")
    for row in result["rows"]:
        print(f"  {row['name']:<46}{format_interval(row['interval']):<26}{format_number(row['rad']):>11}{format_number(row['distance']):>11}  {'да' if row['encloses'] else 'НЕТ'}")
    first, second = result["lipschitz"]
    bound = first * rad(box[0]) + second * rad(box[1])
    print(f"  L1 = sup|df/dx| = {format_number(first)}, L2 = sup|df/dy| = {format_number(second)}, L1 rad X1 + L2 rad X2 = {format_number(bound)}")
    print(f"  {'Выражение':<46}{'rad F':>11}{'L♮':>22}{'оценка ♮':>11}  rad F <= L·rad  rad F <= L♮·rad")
    for name, radius, constants in result["lipschitz_rows"]:
        tree_bound = constants[0] * rad(box[0]) + constants[1] * rad(box[1])
        shown = f"({format_number(constants[0])}, {format_number(constants[1])})"
        print(f"  {name:<46}{format_number(radius):>11}{shown:>22}{format_number(tree_bound):>11}  {'да' if radius <= bound + TOLERANCE else 'нет':<15}{'да' if radius <= tree_bound + TOLERANCE else 'нет'}")
    print_subdivision_study(result["subdivision"])


def plot_one_variable(function, result, name, formula, title, path):
    box = result["box"]
    exact = result["exact"]
    xs = numpy.linspace(box[0], box[1], 1500)
    figure = Figure(figsize=(9, 5))
    axes = figure.subplots()
    axes.plot(xs, function(xs), linewidth=2, label=formula)
    axes.axhline(exact[0], linestyle="--", label=f"Точный минимум = {exact[0]:.4f}")
    axes.axhline(exact[1], linestyle="--", label=f"Точный максимум = {exact[1]:.4f}")
    natural = result["natural"]
    bicentered = result["bicentered"]
    axes.axhspan(natural[0], natural[1], alpha=0.10, label=f"ЕИР {format_interval(natural)}")
    axes.axhspan(bicentered[0], bicentered[1], alpha=0.12, label=f"Бауманн {format_interval(bicentered)}")
    extremes = [result["argmin"], result["argmax"]]
    axes.scatter(extremes, [function(x) for x in extremes], zorder=5, label="Точки минимума и максимума")
    inflections = result.get("inflections", [])
    if inflections:
        axes.scatter(inflections, [function(x) for x in inflections], marker="s", zorder=5, label="Точки перегиба")
    axes.set_xlabel("x")
    axes.set_ylabel(name)
    axes.set_title(title)
    axes.grid(True, linestyle=":", alpha=0.6)
    axes.legend(fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=180)


def plot_f3(result, surface_path, contour_path):
    box = result["box"]
    grid_x, grid_y = numpy.meshgrid(numpy.linspace(box[0][0], box[0][1], 220), numpy.linspace(box[1][0], box[1][1], 220))
    grid_z = f3(grid_x, grid_y)
    figure = Figure(figsize=(9, 7))
    axes = figure.add_subplot(projection="3d")
    axes.plot_surface(grid_x, grid_y, grid_z, alpha=0.85)
    axes.set_xlabel("x")
    axes.set_ylabel("y")
    axes.set_zlabel("f3(x,y)")
    axes.set_title("f3(x,y) = x·exp(−x²) + y² − xy")
    figure.tight_layout()
    figure.savefig(surface_path, dpi=180)
    figure = Figure(figsize=(8, 6))
    axes = figure.subplots()
    contours = axes.contour(grid_x, grid_y, grid_z, levels=18)
    axes.clabel(contours, inline=True, fontsize=8)
    width = box[0][1] - box[0][0]
    height = box[1][1] - box[1][0]
    axes.add_patch(Rectangle((box[0][0], box[1][0]), width, height, fill=False, linewidth=2, label="Брус X"))
    low, high = result["argmin"], result["argmax"]
    exact = result["exact"]
    axes.scatter([low[0]], [low[1]], s=60, zorder=5, clip_on=False, label=f"min: ({low[0]:g}, {low[1]:g}), f = {exact[0]:.4f}")
    axes.scatter([high[0]], [high[1]], s=60, zorder=5, clip_on=False, label=f"max: ({high[0]:g}, {high[1]:g}), f = {exact[1]:.4f}")
    for x, y, value, _ in result["stationary"]:
        axes.scatter([x], [y], marker="x", s=60, color="black", zorder=5, label=f"седло: ({x:.4f}, {y:.4f}), f = {value:.4f}")
    axes.set_xlabel("x")
    axes.set_ylabel("y")
    axes.set_title("Линии уровня f3(x,y)")
    axes.grid(True, linestyle=":", alpha=0.5)
    axes.legend(fontsize=9)
    figure.tight_layout()
    figure.savefig(contour_path, dpi=180)


def save_plots(f1_result, f2_result, f3_result):
    folder = Path(__file__).resolve().parent / "plots"
    folder.mkdir(exist_ok=True)
    plot_one_variable(f1, f1_result, "f1(x)", r"$f_1(x)=x^3-3x^2+2$", "Функция f1 и интервальные оценки", folder / "f1.png")
    plot_one_variable(f2, f2_result, "f2(x)", r"$f_2(x)=(x^2-2)e^{-x^2}+\sin x$", "Функция f2 на X = [-2, 2] и интервальные оценки", folder / "f2.png")
    plot_f3(f3_result, folder / "f3_surface.png", folder / "f3_contours.png")
    return folder


def main():
    examples = textbook_examples()
    f1_result = solve_f1()
    f2_result = solve_f2()
    f3_result = solve_f3()
    print_textbook_examples(examples)
    print()
    print_one_variable("Функция f1(x) = x^3 - 3x^2 + 2", f1_result)
    print()
    print_f2(f2_result)
    print()
    print_f3(f3_result)
    folder = save_plots(f1_result, f2_result, f3_result)
    print()
    print(f"Графики сохранены в {folder.name}/: f1.png, f2.png, f3_surface.png, f3_contours.png")


if __name__ == "__main__":
    main()
