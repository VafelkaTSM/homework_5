namespace ThermConductSim;

/// <summary>
/// Библиотека функций условий эксперимента.
///
/// Все функции хранятся в словарях под строковыми ключами. JSON-файл условий
/// (conditions.json) ссылается на функцию только ключом; сама функция берётся
/// из словаря. Чтобы добавить свою функцию, достаточно дописать её в нужный
/// словарь под новым ключом — код загрузчика и ядра менять не нужно.
///
/// Два словаря:
/// <list type="bullet">
/// <item><see cref="BoundaryConditions"/> — функции времени <c>t → значение</c> для
/// граничных условий (температура стенки, тепловой поток, температура среды, α);</item>
/// <item><see cref="InitialTemperatures"/> — начальное распределение температуры
/// <c>T(x, y, z)</c>, координаты — в метрах, начало координат в углу куба.</item>
/// </list>
/// </summary>
public static class ThermalFunctions
{
    /// <summary>
    /// Функции граничных условий: аргумент — время расчёта, с; результат — значение, К
    /// (температура стенки / температура среды) или Вт/м² (тепловой поток / α — Вт/(м²·К)).
    /// </summary>
    public static readonly Dictionary<string, Func<double, double>> BoundaryConditions = new(StringComparer.OrdinalIgnoreCase)
    {
        ["const_0"] = _ => 0.0,
        ["const_300"] = _ => 300.0,
        ["const_400"] = _ => 400.0,
        ["const_500"] = _ => 500.0,
        ["linear_heating"] = t => 300.0 + 10.0 * t,                 // нагрев: +10 К каждую секунду
        ["linear_cooling"] = t => 400.0 - 10.0 * t,                 // охлаждение: −10 К каждую секунду
        ["sin_pulse"] = t => 350.0 + 50.0 * Math.Sin(2.0 * Math.PI * t / 10.0), // импульс 300…400 К, период 10 с
        ["step_400"] = t => t < 5.0 ? 300.0 : 400.0,                // скачок до 400 К на 5-й секунде
    };

    /// <summary>
    /// Начальные распределения температуры: аргументы — координаты центра ячейки, м;
    /// результат — температура, К. Начало координат — угол куба {x, y, z} = min.
    /// </summary>
    public static readonly Dictionary<string, InitialTemperatureDelegate> InitialTemperatures = new(StringComparer.OrdinalIgnoreCase)
    {
        ["uniform_300"] = (x, y, z) => 300.0,
        ["linear_gradient_x"] = (x, y, z) => 300.0 + 10000.0 * x,   // градиент +10 К на каждый мм по X
        ["hot_center"] = (x, y, z) =>                                // разогретый центр куба 16 мм
            300.0 + 200.0 * Math.Exp(-((x - 0.008) * (x - 0.008) + (y - 0.008) * (y - 0.008) + (z - 0.008) * (z - 0.008))
                                     / (2.0 * 0.004 * 0.004)),
    };

    /// <summary>
    /// Найти функцию граничного условия по ключу; ошибка перечисляет все доступные ключи.
    /// </summary>
    public static Func<double, double> GetBoundaryFunction(string key)
    {
        if (BoundaryConditions.TryGetValue(key, out Func<double, double>? function))
        {
            return function;
        }
        throw new InvalidDataException(
            $"неизвестная функция граничного условия \"{key}\"; доступные: {ListKeys(BoundaryConditions)}");
    }

    /// <summary>
    /// Найти начальное распределение температуры по ключу; ошибка перечисляет все доступные ключи.
    /// </summary>
    public static InitialTemperatureDelegate GetInitialTemperature(string key)
    {
        if (InitialTemperatures.TryGetValue(key, out InitialTemperatureDelegate? function))
        {
            return function;
        }
        throw new InvalidDataException(
            $"неизвестная функция начального распределения \"{key}\"; доступные: {ListKeys(InitialTemperatures)}");
    }

    /// <summary>Список ключей словаря через запятую — для сообщений об ошибках.</summary>
    private static string ListKeys<TValue>(Dictionary<string, TValue> dictionary) =>
        string.Join(", ", dictionary.Keys.OrderBy(key => key, StringComparer.OrdinalIgnoreCase));
}
