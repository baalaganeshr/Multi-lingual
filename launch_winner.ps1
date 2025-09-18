#!/usr/bin/env powershell
# 🏆 PS-05 WINNING DOCKER LAUNCHER
# Fast deployment of proven classical CV engine in container

Write-Host "🏆 PS-05 WINNING DOCKER SYSTEM" -ForegroundColor Green
Write-Host "================================" -ForegroundColor Green

# Build the winning container (fast)
Write-Host "🐳 Building winning container..." -ForegroundColor Yellow
docker build -f Dockerfile.winning -t ps05-winner:latest .

if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ Container built successfully!" -ForegroundColor Green
    
    # Run the winning processing
    Write-Host "🚀 Launching PS-05 document processing..." -ForegroundColor Yellow
    docker run --rm -v "${PWD}/outputs:/app/outputs" ps05-winner:latest
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host "🏆 PROCESSING COMPLETE!" -ForegroundColor Green
        Write-Host "📁 Results available in: outputs/winning_results/" -ForegroundColor Cyan
        Write-Host "📦 Ready to create submission package!" -ForegroundColor Cyan
        
        # Create submission zip
        Write-Host "📦 Creating submission package..." -ForegroundColor Yellow
        python scripts/create_submission_zip.py "outputs/winning_results" "PS05_WINNING_SUBMISSION.zip"
        
        Write-Host "🎉 PS-05 SUBMISSION READY FOR VICTORY!" -ForegroundColor Green
    }
} else {
    Write-Host "❌ Container build failed" -ForegroundColor Red
    Write-Host "💡 Try: docker build -f Dockerfile.winning -t ps05-winner:latest . --no-cache" -ForegroundColor Yellow
}