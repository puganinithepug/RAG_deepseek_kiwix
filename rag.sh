#!/bin/bash

start_llama() {
        echo "llama starting"
        ollama serve > ollama.log 2>&1 &
        PID=$!
        echo $PID > ollama_pid
        echo "llama started with PID $PID"
}

case "$1" in 
	--start)
		start_llama
		;;
	--start-rag)
		start_llama
		echo "starting RAG with deepseek..."
		python3 deepseek_rag.py
		;;
	--rag)
		echo "ollama already running, starting RAG with deepseek"
		python3 deepseek_rag.py
		;;
	--stop)
		echo "llama stopping"
		if [ -f ollama_pid ]; then
			PID=$(cat ollama_pid)
			kill $PID
			echo "llama stopped"
		else
			echo "Error ollama_pid not found. Ollama might not be running"
		fi
		;;
	*)
		echo "Usage $0 {--start|--start-rag|--stop}"
		exit 1
		;;
esac


