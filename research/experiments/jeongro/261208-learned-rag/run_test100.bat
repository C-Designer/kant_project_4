@echo off
rem test100 (final, once): team bm25 and frozen candidate A, then model inputs and gpt-6-luna judge. See test100-freeze.md.
chcp 65001 > nul
setlocal
rem run from the repository root (this file lives in the experiment folder)
cd /d "%~dp0..\..\..\.."
set PYTHONUTF8=1
set TOKENIZERS_PARALLELISM=false
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set "PY=%CD%\.venv\Scripts\python.exe"
set "MODULE=research.experiments.jeongro.261208-learned-rag"
set "OUT=outputs\rag\jeongro-261208-learned-rag"
set "OUTT=outputs\rag\jeongro-261208-learned-rag-test100"
if not exist logs mkdir logs
call :log "T1 final: bm25 tuned_hybrid tuned_hybrid_rerank (tuned reranker)"
"%PY%" -u -m %MODULE%.run_rag --runs bm25 tuned_hybrid tuned_hybrid_rerank --sets final --i-confirm-frozen --out-dir %OUTT%\runs --tuned-model %OUT%\tuned\model --reranker-model %OUT%\tuned-reranker\model > logs\T1-test100.log 2>&1 || goto :fail
call :log "T2 fuse k10_w2"
"%PY%" -u -m %MODULE%.fuse_runs --run tuned_hybrid_rerank_rrf_k10_w2 --first-stage tuned_hybrid --reranked tuned_hybrid_rerank --sets final --runs-dir %OUTT%\runs --i-confirm-frozen > logs\T2-test100-fuse.log 2>&1 || goto :fail
call :log "T3 neighbors (w1)"
"%PY%" -u -m %MODULE%.luna_fallback --skip-luna --sets final --runs-dir %OUTT%\runs --i-confirm-frozen > logs\T3-test100-w1.log 2>&1 || goto :fail
call :log "T4 export model inputs and sha256"
"%PY%" -u -m %MODULE%.export_inputs --runs-dir %OUTT%\runs --set final --plain-runs bm25 --neighbor-runs tuned_hybrid_rerank_rrf_k10_w2-w1 --i-confirm-frozen > logs\T4-test100-inputs.log 2>&1 || goto :fail
call :log "T5 judge gpt-6-luna (API)"
"%PY%" -m %MODULE%.judge_sufficiency --runs-dir %OUTT%\runs --runs bm25 tuned_hybrid_rerank_rrf_k10_w2-w1 --sets final --workers 12 > logs\T5-test100-judge.log 2>&1 || goto :fail
call :log "TEST100 DONE"
exit /b 0
:fail
call :log "TEST100 FAILED - see logs"
exit /b 1
:log
echo [%date% %time%] %~1>> logs\status-test100.txt
exit /b 0
