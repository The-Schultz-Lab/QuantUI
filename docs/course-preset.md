# Course preset (for instructors)

By default QuantUI offers every method and basis set it supports. For a
course you can trim the **Method** and **Basis Set** lists on the Calculate
tab to the ones your lab uses, for example only RHF and B3LYP with STO-3G and
6-31G\*. Students then see a short note under Calculation Setup saying that
the lists were chosen by their instructor.

Only the setup dropdowns change. History, Compare and results saved earlier
keep working with any method or basis set, and the command-line tools are
not limited.

## Ways to set it

Use whichever suits your deployment. When more than one is set, the first in
this list wins (separately for methods and for basis sets).

### 1. Environment variables

Comma-separated names. Handy in a container definition or a launcher script:

```bash
export QUANTUI_COURSE_METHODS="RHF, B3LYP"
export QUANTUI_COURSE_BASIS_SETS="STO-3G, 6-31G*"
```

### 2. A preset file

Point `QUANTUI_COURSE_PRESET` at a JSON file:

```bash
export QUANTUI_COURSE_PRESET=/shared/chem2100/quantui-course.json
```

```json
{
  "name": "CHEM 2100",
  "methods": ["RHF", "B3LYP"],
  "basis_sets": ["STO-3G", "6-31G*"]
}
```

The optional `name` appears in the note students see ("Course preset for
CHEM 2100: …").

### 3. The settings file

Add a `course` section to the QuantUI settings file
(`~/.quantui/settings.json`, or the file named by `QUANTUI_SETTINGS_PATH`):

```json
{
  "_schema_version": 1,
  "course": {
    "name": "CHEM 2100",
    "methods": ["RHF", "B3LYP"],
    "basis_sets": ["STO-3G", "6-31G*"]
  }
}
```

QuantUI keeps this section when it saves the student's own preferences to
the same file. There is no control for it in the app.

## Rules

- Names are matched without regard to case (`b3lyp` works) and shown in
  QuantUI's spelling and order. The supported names are listed under
  [Supported Methods](methods.md).
- An unknown name is ignored and a warning is written to the log. If none of
  the names in a list is valid, students get the full list rather than an
  empty dropdown.
- Leave a list out (or empty) to keep the full list for it.
- If the quantum engine in use supports none of the preset's methods (for
  example PyFock on native Windows), the engine's full list is shown.
- A molecule with unpaired electrons normally switches RHF to UHF. If the
  preset leaves UHF out, the method is not switched: include UHF if the
  course works with radicals or triplets.

## On NCShare or in the Apptainer image

Set the variables in the container's environment, for example in the
`%environment` section of `apptainer/quantui.def`, or with
`apptainer run --env QUANTUI_COURSE_METHODS="RHF,B3LYP" quantui.sif app`.
A preset file on a shared path (`QUANTUI_COURSE_PRESET`) lets you change the
lists for a new term without rebuilding the image.
