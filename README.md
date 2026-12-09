# circuit_safety

RF safety board for tFUS (STM32F401 Nucleo, Tomco amplifier).

![3D render of the safety board, top view](documentation/board_documentation/figures/pcb3d_top_crop.png)

*3D render of the board from the KiCad model (top view, without the Nucleo module; a few parts are drawn as simple blocks).*

> [!WARNING]
> **Disclaimer.** This design has **not been reviewed or approved by an Institutional Review Board (IRB)**. It is not a certified medical device and must not be used on human subjects. Anyone who reproduces, builds, modifies or uses any part of this project does so entirely at their own risk: the author accepts no responsibility or liability for any injury, damage or loss that may result.

## Status

The board **has not been manufactured yet**. The design has been checked by simulation and analysis only; nothing has been measured on hardware.

| Folder | Content |
|---|---|
| `software/` | `GUI_tfus` graphical interface (Python, tests), including the MBN neuronavigation tool |
| `firmware/` | STM32 firmware (`firmware/stm32f401`), calibration profiles, tests |
| `hardware/` | KiCad board (`board_safety`), enclosure (`enclosure`), simulations (`simulation`), design and verification scripts (`tools`) |
| `fabrication/` | Fabrication package (Gerbers, BOM, pick and place) and purchasing documents (`purchasing`) |
| `documentation/` | Board documentation (`board_documentation`, PDF REV 1.0), bench to-do list (`todo.pdf`), references, schematics |

The scripts in `hardware/tools` and `documentation/board_documentation/src` are run from the root of this folder.

