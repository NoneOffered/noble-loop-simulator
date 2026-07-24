/** Selectable crank-angle and sweep plot catalogs. */

export type CyclePlotId =
  | 'P_cyl'
  | 'P_manifolds'
  | 'T_cyl'
  | 'T_zones'
  | 'V_cyl'
  | 'm_cyl'
  | 'mdot_valves'
  | 'mdot_injection'
  | 'Y_species'
  | 'tau_ignition'
  | 'I_knock'
  | 'Q_wall'
  | 'Q_wall_cum';

export interface CyclePlotDef {
  id: CyclePlotId;
  label: string;
  chartId: string;
  /** Keys into cycle-plot payload.series */
  series: string[];
  yTitle: string;
  colors?: string[];
  /** If true (default), render once per cylinder. Manifold / system plots are shared. */
  perCylinder?: boolean;
}

export interface SweepKpiDef {
  key: string;
  label: string;
  yTitle: string;
  scale?: number;
}

/** Individual KPI series for 1-D sweeps (each plottable alone). */
export const SWEEP_KPI_DEFS: SweepKpiDef[] = [
  { key: 'indicated_power_kW', label: 'Indicated power', yTitle: 'Indicated power, Pᵢ [kW]' },
  { key: 'brake_power_est_kW', label: 'Brake power', yTitle: 'Brake power, P_b [kW]' },
  { key: 'brake_torque_Nm', label: 'MBT (brake torque)', yTitle: 'Brake torque, T_b [N·m]' },
  { key: 'electric_power_est_kW', label: 'Electric power', yTitle: 'Electric power, P_e [kW]' },
  { key: 'IMEP_bar_mean', label: 'IMEP', yTitle: 'IMEP [bar]' },
  { key: 'BMEP_bar_mean', label: 'BMEP', yTitle: 'BMEP [bar]' },
  { key: 'PMEP_bar_mean', label: 'PMEP', yTitle: 'PMEP [bar]' },
  { key: 'CMEP_bar_mean', label: 'CMEP', yTitle: 'CMEP [bar]' },
  {
    key: 'volumetric_efficiency_mean',
    label: 'Volumetric efficiency',
    yTitle: 'Volumetric efficiency, η_v [%]',
    scale: 100,
  },
  { key: 'combustion_duration_deg', label: 'Burn duration Δθ_b', yTitle: 'Burn duration, Δθ_b [degCA]' },
  {
    key: 'tau_mean_ms',
    label: 'Mean autoignition τ',
    yTitle: 'Mean end-gas autoignition delay, τ̄ [ms]',
  },
  {
    key: 'tau_min_ms',
    label: 'Min autoignition τ',
    yTitle: 'Minimum end-gas autoignition delay, τ_min [ms]',
  },
  {
    key: 'I_max',
    label: 'Livengood–Wu I_max',
    yTitle: 'Livengood–Wu integral peak, I_max [–]',
  },
  {
    key: 'theta_autoignition_deg',
    label: 'Autoignition θ_AI',
    yTitle: 'Autoignition crank angle, θ_AI [deg aTDC]',
  },
  { key: 'eta_indicated_thermal', label: 'ηᵢ', yTitle: 'Indicated thermal efficiency, ηᵢ [%]', scale: 100 },
  { key: 'eta_brake_thermal', label: 'η_b', yTitle: 'Brake thermal efficiency, η_b [%]', scale: 100 },
  { key: 'P_peak_bar', label: 'P_max', yTitle: 'Peak cylinder pressure, P_max [bar]' },
  { key: 'dP_dtheta_max_bar_per_deg', label: 'max dP/dθ', yTitle: 'max |dP/dθ| [bar/deg]' },
  { key: 'ISFC_g_per_kWh', label: 'ISFC', yTitle: 'ISFC [g/kWh]' },
  { key: 'BSFC_g_per_kWh', label: 'BSFC', yTitle: 'BSFC [g/kWh]' },
  {
    key: 'system_total_mass_kg',
    label: 'Total system mass',
    yTitle: 'Total system mass [kg]',
  },
  { key: 'P_cyl_mean_bar', label: 'Mean cyl P', yTitle: 'Mean cylinder pressure [bar]' },
  { key: 'T_cyl_mean_K', label: 'Mean cyl T', yTitle: 'Mean cylinder temperature [K]' },
  { key: 'P_im_mean_bar', label: 'Mean IM P', yTitle: 'Mean intake-manifold pressure [bar]' },
  { key: 'T_im_mean_K', label: 'Mean IM T', yTitle: 'Mean intake-manifold temperature [K]' },
  { key: 'P_em_mean_bar', label: 'Mean EM P', yTitle: 'Mean exhaust-manifold pressure [bar]' },
  { key: 'T_em_mean_K', label: 'Mean EM T', yTitle: 'Mean exhaust-manifold temperature [K]' },
  { key: 'P_cd_mean_bar', label: 'Mean CD P', yTitle: 'Mean condenser pressure [bar]' },
  { key: 'T_cd_mean_K', label: 'Mean CD T', yTitle: 'Mean condenser temperature [K]' },
  { key: 'mdot_o2_inj_g_s', label: 'O₂ injection ṁ', yTitle: 'O₂ injection rate, ṁ_O₂ [g/s]' },
  { key: 'mdot_h2_inj_g_s', label: 'H₂ injection ṁ', yTitle: 'H₂ injection rate, ṁ_H₂ [g/s]' },
  { key: 'mdot_o2_g_s', label: 'O₂ injection (cmd)', yTitle: 'Commanded O₂ injection rate [g/s]' },
];

export const DEFAULT_SWEEP_KPIS = [
  'indicated_power_kW',
  'brake_power_est_kW',
  'brake_torque_Nm',
  'IMEP_bar_mean',
  'eta_indicated_thermal',
  'P_peak_bar',
  'tau_mean_ms',
];

export const CYCLE_PLOT_DEFS: CyclePlotDef[] = [
  {
    id: 'P_cyl',
    label: 'Cylinder pressure',
    chartId: 'NL-CH-04',
    series: ['P_cyl_bar'],
    yTitle: 'Cylinder pressure, P [bar]',
    colors: ['#111111'],
  },
  {
    id: 'P_manifolds',
    label: 'Manifold pressures',
    chartId: 'NL-CH-04',
    series: ['P_im_bar', 'P_em_bar', 'P_cd_bar'],
    yTitle: 'Pressure, P [bar]',
    colors: ['#2471a3', '#c0392b', '#1e8449'],
    perCylinder: false,
  },
  {
    id: 'T_cyl',
    label: 'Cylinder temperature (bulk)',
    chartId: 'NL-CH-07',
    series: ['T_cyl_K'],
    yTitle: 'Cylinder temperature, T [K]',
    colors: ['#c0392b'],
  },
  {
    id: 'T_zones',
    label: 'Unburned / burned temperatures',
    chartId: 'NL-CH-07b',
    series: ['T_u_K', 'T_b_K', 'T_cyl_K'],
    yTitle: 'Temperature, T [K]',
    colors: ['#2471a3', '#c0392b', '#7f8c8d'],
  },
  {
    id: 'V_cyl',
    label: 'Cylinder volume',
    chartId: 'NL-CH-09',
    series: ['V_cyl_m3'],
    yTitle: 'Cylinder volume, V [m³]',
    colors: ['#111111'],
  },
  {
    id: 'm_cyl',
    label: 'Cylinder mass',
    chartId: 'NL-CH-07',
    series: ['m_cyl_kg'],
    yTitle: 'Cylinder mass, m [kg]',
    colors: ['#117a65'],
  },
  {
    id: 'mdot_valves',
    label: 'Valve mass flow',
    chartId: 'NL-CH-08',
    series: ['mdot_int_kg_s', 'mdot_exh_kg_s'],
    yTitle: 'Mass flow rate, ṁ [kg/s]',
    colors: ['#2471a3', '#c0392b'],
  },
  {
    id: 'mdot_injection',
    label: 'Injector mass flow',
    chartId: 'NL-CH-13',
    series: ['mdot_h2_inj_kg_s', 'mdot_o2_inj_kg_s'],
    yTitle: 'Injection rate, ṁ [kg/s]',
    colors: ['#7d3c98', '#2471a3'],
    perCylinder: false,
  },
  {
    id: 'Y_species',
    label: 'Species mass fractions',
    chartId: 'NL-CH-10',
    series: ['Y_O2', 'Y_H2', 'Y_H2O', 'Y_AR'],
    yTitle: 'Mass fraction, Y [–]',
    colors: ['#2471a3', '#7d3c98', '#1192e8', '#525252'],
  },
  {
    id: 'tau_ignition',
    label: 'Ignition delay τ',
    chartId: 'NL-CH-25',
    series: ['tau_s'],
    yTitle: 'Ignition delay, τ [s]',
    colors: ['#b45309'],
  },
  {
    id: 'I_knock',
    label: 'Livengood–Wu integral',
    chartId: 'NL-CH-26',
    series: ['I_knock'],
    yTitle: 'Livengood–Wu integral, I [–]',
    colors: ['#7d3c98'],
  },
  {
    id: 'Q_wall',
    label: 'Cylinder wall heat rate',
    chartId: 'NL-CH-27',
    series: ['Q_wall_kW'],
    yTitle: 'Heat from gas → wall [kW]',
    colors: ['#c0392b'],
  },
  {
    id: 'Q_wall_cum',
    label: 'Cylinder wall heat (cumulative)',
    chartId: 'NL-CH-27',
    series: ['Q_wall_cum_kJ'],
    yTitle: 'Cumulative heat from gas → wall [kJ]',
    colors: ['#922b21'],
  },
];

export const DEFAULT_CYCLE_PLOTS: CyclePlotId[] = [
  'P_cyl',
  'P_manifolds',
  'T_cyl',
  'T_zones',
];

export const DEFAULT_MAP_QTYS = [
  'indicated_power_kW',
  'P_cyl_mean_bar',
  'T_cyl_mean_K',
  'P_im_mean_bar',
  'T_im_mean_K',
];
