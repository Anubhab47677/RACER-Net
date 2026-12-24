import copy
import math
import pytest
from scripts.final_validation import verify_calibration, junit_counts
from backend.tests.test_api_smoke import DummyPipeline
from PIL import Image

@pytest.fixture
def sample():
    data=DummyPipeline('racer_full',42).predict(Image.new('RGB',(1,1)),'caption')
    p=math.sqrt(.9)/(math.sqrt(.9)+math.sqrt(.1))
    data['probabilities']={'authentic':1-p,'misleading':p};data['confidence']=p
    return data, {'racer_full_42':copy.deepcopy(data['calibration'])}

def test_calibration_verified(sample):
    verify_calibration(sample[0],'racer_full',42,sample[1])

@pytest.mark.parametrize('kind',['temperature','probability','weight','label','attribution'])
def test_invalid_results_detected(sample,kind):
    d,saved=sample
    if kind=='temperature': d['calibration']['temperature']=3
    if kind=='probability': d['probabilities']={'authentic':.26,'misleading':.74};d['confidence']=.74
    if kind=='weight': d['fusion_weights']={'image':.6,'text':.4}
    if kind=='label': d['raw_label']=1
    if kind=='attribution': d['modality_attribution']['target_raw_label']=1
    with pytest.raises(RuntimeError): verify_calibration(d,'racer_full',42,saved)

def test_junit_counts(tmp_path):
    p=tmp_path/'report.xml';p.write_text('<testsuites><testsuite><testcase/><testcase><skipped/></testcase><testcase><failure/></testcase><testcase><error/></testcase></testsuite></testsuites>')
    assert junit_counts(p)=={'tests':4,'failures':1,'errors':1,'skipped':1}
