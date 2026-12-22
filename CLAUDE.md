# CLAUDE.md

## Commands

```bash
rm -rf dist/
python -m build
python -m pip install dist/*.whl
python -c "import eregion; import eregion.core, eregion.datamodels, eregion.flow, eregion.tasks, eregion.utils, eregion.configs"
```

Code lives in `src/eregion`. Import it as `eregion.<subpackage>`.

## Code map

- `configs/`: YAML files. Load and check them in `config.py`.
- `core/`: math and image work. No task or flow code here.
- `datamodels/`: Pydantic models. Images and task results live here.
- `flow/`: YAML flows (DAGs of tasks). `refs.py` parses result references, `nodes.py` builds
  nodes and flows from config, `runner.py` runs them in order. "Pipeline" is kept free for
  external orchestrators (e.g. Prefect) that will execute flows.
- `tasks/`: Task code and task result code. Base classes are in `tasks/task.py`.
- `utils/`: FITS/image I/O, small helpers, and logging.

### Rules for big things

- `Mappable` is a typed Pydantic model. It acts like a mapping and can make JSON.
- Every `Task` child needs `task_result: TaskResult`. `run()` uses eregion models. `__call__()` uses NumPy.
- `LazyTask.lazy_run()` gives result batches. `LazyTask.run()` joins them with `TaskResult.combine()`.
- `DetImage` turns detector FITS data into named outputs. `ImageBundle` finds and groups images with pandas. Focal-plane types join detector images.
- Config knows `!slice [start, stop]` and `${name}` / `${name:default}`.
- Flow YAML makes DAGs; the top-level key is `flows:`. `lazy: true` needs a source node with `lazy_run()`.

## Make code good

- Read nearby code first. Use helpers already here.
- Change only what you need. Do not break old users unless asked.
- Put math in `core`. Keep flow code out of math. Use typed models between tasks.
- Check inputs. Bad input gets the correct corresponding error subclass. Say what is bad. Do not hide bad state.
- Keep types safe. No useless casts. 
- No huge `try` blocks. 
- No copied code. No duplicate code.
- No new packages unless needed.
- Add or fix small tests when behavior changes. Run the tests and build that matter.
- Copy nearby format. Use `:param:` and `:return:` docstrings. Comment only hard parts.
- New detector and flow YAML must match `configs/detectors/basic_ccd.yaml` and `configs/flows/example.yaml`.
- Put changelog text in a changelog file. Not here.

## Talk

- Be short and clear. Say broken changes or security danger first.
- Write plainly and directly. No stock phrases or jargon, and no "it is not X, it is Y" sentences.
