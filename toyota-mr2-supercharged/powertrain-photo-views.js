// Camera fits use the physical model in millimetres, exported in glTF coordinates.
// The last two references are a US 4A-GZE on a stand with its belts removed.
const benchParts = /^MR2_Eng_(?!4AGZE_OilCooler|Battery|Coolant|Harness_(?!Starter)|Intercooler|Clutch|Intake_AirMeter|Accessory_(?:ACGrommets|Leads|Belt)|Ignition_Coil|ThrottleCable_(?:Actuator|Sheaths)|Supercharger_Discharge|Supercharger_SC12_Outlet)/;
export const powertrainPhotoViews = {
  "4A-GZE Supercharged engine": {
    theta: -3.1028614, phi: 0.6029109, roll: -0.0023082,
    distance: 110.2198938, fov: 21.8080637, center: [-56.1275816, 56.1281, 0.5664462],
    panels: { engineLid: 0.95433 },
  },
  "Engine bay and raised vented lid": {
    theta: 2.2330314, phi: 1.1584642, roll: -0.1781647,
    distance: 147.715269, fov: 19.224273, center: [-65.179288, 50.888889, 11.52199],
    panels: { engineLid: 1 },
  },
  "Intercooler and clamped charge hoses": {
    theta: -2.819686, phi: 0.65, roll: -0.5138194,
    distance: 64.979863, fov: 20.2, center: [-53.8412365, 42.4769, -3.4857098],
    panels: { engineLid: 1 },
  },
  "4A-GZE intake plumbing and hoses": {
    theta: -3.251309, phi: 0.628, roll: 0.1736564,
    distance: 91.5452526, fov: 20.2217143, center: [-57.0413017, 38.1548, 10.4286654],
    panels: { engineLid: 1 },
  },
  "Ignition leads and plug boots": {
    theta: 2.7528034, phi: 0.99, roll: 0.0882812,
    distance: 70.8357725, fov: 11.2, center: [-55.6068279, 41.8525, 10.5578761],
    panels: { engineLid: 1 },
  },
  "Rear compartment harness connectors": {
    theta: 3.1399793, phi: 0.6437697, roll: -0.0094277,
    distance: 15.8433415, fov: 48.6940279, center: [-78.6747015, 40.6389649, 25.8765339],
    panels: { trunk: 1 }, hide: /^MR2_Trunk_ServiceCarpet(?:_|$)/,
  },
  "E51 transaxle case and cooler pipe": {
    theta: 0.6834073, phi: 2.9641002, roll: -0.6884857,
    distance: 36.288269, fov: 36.993464, center: [-59.667867, 18.055556, -8.29983],
    hideFloor: true,
  },
  "Transaxle output and rear CV axle": {
    theta: 1.05289, phi: 2.1, roll: -0.15,
    distance: 37.667545, fov: 39.996405, center: [-70.613687, 18.6, -26.434531],
    hideFloor: true,
  },
  "Rear drivetrain viewed from below": {
    theta: 3.15, phi: 2.4228476, roll: -0.008,
    distance: 92.072407, fov: 36.004165, center: [-77.161086, 18.055556, 3.035753],
    hideFloor: true,
  },
  "4A-GZE pulleys and supercharger": {
    theta: 2.1004003, phi: 1.1495811, roll: 0.0036819,
    distance: 51.8812665, fov: 40.8848111, center: [-59.14528, 35.9890539, 18.471108],
    isolate: benchParts, background: 0xeae8e6,
  },
  "Cam covers and distributor": {
    theta: 2.6653372, phi: 0.7597417, roll: 0.0338212,
    distance: 29.7722081, fov: 52.5581175, center: [-56.7580927, 41.8525, 12.9266486],
    isolate: benchParts, background: 0xeae8e6,
  },
};
