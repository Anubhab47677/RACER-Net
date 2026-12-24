import pytest
from backend.app.services.research_service import ResearchService

def write_report(root, name, count):
    p=root/'phase6'/name
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text('model,dataset,seed,coverage,risk\n'+'racer_full,primary_test,42,0.5,0.1\n'*count)

def test_risk_report_above_original_limit(tmp_path):
    write_report(tmp_path,'risk_coverage_results.csv',22000)
    result=ResearchService(tmp_path).read('risk_coverage')
    assert result['row_count']==22000

def test_other_report_still_bounded(tmp_path):
    write_report(tmp_path,'calibration_summary.csv',20001)
    with pytest.raises(ValueError): ResearchService(tmp_path).read('calibration')

def test_risk_report_still_bounded(tmp_path):
    write_report(tmp_path,'risk_coverage_results.csv',50001)
    with pytest.raises(ValueError): ResearchService(tmp_path).read('risk_coverage')
