from typing import Annotated

import attrs
import numpy as np
import pytest

from eregion.datamodels import DetImage, ImageBundle
from eregion.datamodels.focalplaneimage import FPImageBundle
from eregion.experimental.result_keys import make_key
from eregion.experimental.result_markers import ImageVar, TargetMarker, column, image_var
from eregion.experimental.results import AggregateTaskResult, TaskResult, TaskResultCollector, task_result


@task_result
class BiasRow(TaskResult):
    mean: float
    data: DetImage = image_var()
    diag: Annotated[DetImage | None, ImageVar(target="diagnostics")] = None


def key(det_id="A"):
    return make_key({"det_id": det_id, "output": 1})


def image(i=0):
    return DetImage(data=np.full((4, 4), float(i)),
                    meta={"name": "D1", "filename": f"bias{i}.fits", "image_type": {"type": "bias"}})


def freeze(*rows, result_class=BiasRow):
    collector = TaskResultCollector(result_class)
    for row in rows:
        collector.add(row)
    return collector.freeze()


def row(k=None, data=None, diag=None):
    return BiasRow(key=k or key(), mean=1.0, data=data or image(), diag=diag)


def test_image_var_markers_and_target_names():
    assert BiasRow._markers["data"] == ImageVar()
    assert BiasRow._markers["diag"] == ImageVar(target="diagnostics")
    assert BiasRow._markers["data"].target_name("data") == "data"
    assert BiasRow._markers["diag"].target_name("diag") == "diagnostics"


def test_targets_list_images_after_tables_in_field_order():
    agg = freeze(row())

    assert agg.targets == {"table": "dataframe", "data": "images", "diagnostics": "images"}


def test_image_of_the_wrong_class_is_rejected():
    with pytest.raises(TypeError, match="'data' is an ImageVar of ImageBundle, so it must hold a DetImage"):
        BiasRow(key=key(), mean=1.0, data="not an image")


def test_bundle_class_decides_the_image_class():
    @task_result
    class FPRow(TaskResult):
        fp: object = image_var(bundle=FPImageBundle)

    with pytest.raises(TypeError, match="must hold a FocalPlaneImage"):
        FPRow(key=key(), fp=image())


def test_image_target_named_like_a_table_is_an_error():
    with pytest.raises(TypeError, match="target 'ptc' of field 'data' is also a table"):
        @task_result
        class Row(TaskResult):
            mean: float = column(target="ptc")
            data: DetImage = image_var(target="ptc")


def test_two_fields_owning_one_target_is_an_error():
    with pytest.raises(TypeError, match="fields 'data' and 'other' both write target 'data'"):
        @task_result
        class Row(TaskResult):
            data: DetImage = image_var()
            other: DetImage = image_var(target="data")


def test_bundle_holds_the_original_images_in_order_aligned_with_the_keys():
    images = [image(0), image(1), image(2)]
    keys = [key("B"), key("A"), key("B")]

    agg = freeze(*(row(k, data=im) for k, im in zip(keys, images)))

    bundle = agg["data"]
    assert type(bundle) is ImageBundle
    assert [im is orig for im, orig in zip(bundle, images)] == [True, True, True]
    assert list(agg.key_index) == [tuple(k) for k in keys]
    assert list(agg.key_index.names) == ["det_id", "output"]
    assert agg["table"].index.equals(agg.key_index)


def test_optional_image_absent_in_every_result_is_none():
    agg = freeze(row(), row())

    assert agg["diagnostics"] is None
    assert "diagnostics" in agg.targets


def test_optional_image_present_in_every_result_is_a_bundle():
    diags = [image(5), image(6)]

    agg = freeze(row(diag=diags[0]), row(diag=diags[1]))

    assert list(agg["diagnostics"]) == diags


def test_image_present_in_only_some_results_is_an_error():
    with pytest.raises(ValueError, match="'diag' holds an image in 1 of 2 results"):
        freeze(row(diag=image()), row())


def test_empty_collector_gives_empty_bundles():
    agg = TaskResultCollector(BiasRow).freeze()

    assert len(agg) == 0
    assert type(agg["data"]) is ImageBundle and len(agg["data"]) == 0
    assert type(agg["diagnostics"]) is ImageBundle and len(agg["diagnostics"]) == 0


def test_length_comes_from_the_keys_without_any_table():
    @task_result
    class ImageOnly(TaskResult):
        data: DetImage = image_var()

    agg = freeze(ImageOnly(key=key(), data=image()), ImageOnly(key=key(), data=image()),
                 result_class=ImageOnly)

    assert len(agg) == 2
    assert agg.targets == {"data": "images"}


def test_concat_joins_bundles_and_keys_in_order():
    images = [image(0), image(1), image(2)]
    first = freeze(row(key("A"), data=images[0]))
    second = freeze(row(key("B"), data=images[1]), row(key("C"), data=images[2]))

    agg = AggregateTaskResult.concat([first, second])

    assert list(agg["data"]) == images
    assert [k[0] for k in agg.key_index] == ["A", "B", "C"]
    assert len(agg) == 3
    assert len(first["data"]) == 1


def test_concat_keeps_an_absent_image_target_absent():
    agg = AggregateTaskResult.concat([freeze(row()), freeze(row())])

    assert agg["diagnostics"] is None


def test_concat_of_present_and_absent_images_is_an_error():
    with pytest.raises(ValueError, match="'diag' holds images in some aggregates and not in others"):
        AggregateTaskResult.concat([freeze(row(diag=image())), freeze(row())])


def test_concat_skips_empty_aggregates_with_images():
    empty = TaskResultCollector(BiasRow).freeze()

    agg = AggregateTaskResult.concat([empty, freeze(row()), empty])

    assert len(agg["data"]) == 1
    assert agg["diagnostics"] is None


def test_target_marker_without_collect_and_concat_cannot_be_created():
    @attrs.frozen(kw_only=True)
    class NoCollect(TargetMarker):
        kind = "things"

        def validate(self, name, value):
            pass

    with pytest.raises(TypeError, match="abstract methods 'collect', 'concat'"):
        NoCollect()
