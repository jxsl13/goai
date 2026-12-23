package main

import (
	"context"
	"fmt"
)

type embeddingJob struct {
	ctx    context.Context
	inputs [][]int
	tokens int
	done   chan embeddingReply
}

type embeddingReply struct {
	hidden [][]float32
	err    error
}

// Senders can leave the queue until the worker takes ownership of their
// input slices. Once accepted, wait until the GPU has finished reading them.
func (e *embeddingEngine) submitEmbeddingGroup(ctx context.Context, group [][]int, tokens int) ([][]float32, error) {
	if e.jobs == nil {
		return e.forward(ctx, group)
	}
	job := embeddingJob{ctx: ctx, inputs: group, tokens: tokens, done: make(chan embeddingReply, 1)}
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-e.stop:
		return nil, fmt.Errorf("gollama: embedding encoder is closed")
	case e.jobs <- job:
	}
	reply := <-job.done
	return reply.hidden, reply.err
}

// Start immediately when idle. After a pass, take the groups already
// waiting up to the configured slot and token limits. The first group
// that does not fit starts the next pass.
func (e *embeddingEngine) serveEmbeddingJobs() {
	var next embeddingJob
	for {
		if next.done == nil {
			select {
			case <-e.stop:
				return
			case next = <-e.jobs:
			}
		}
		if err := next.ctx.Err(); err != nil {
			next.done <- embeddingReply{err: err}
			next = embeddingJob{}
			continue
		}
		batch := []embeddingJob{next}
		tokens, slots := next.tokens, len(next.inputs)
		next = embeddingJob{}
	collect:
		for tokens < e.batchTokens && (e.batchSlots < 1 || slots < e.batchSlots) {
			select {
			case job := <-e.jobs:
				if err := job.ctx.Err(); err != nil {
					job.done <- embeddingReply{err: err}
					continue
				}
				if job.tokens > e.batchTokens-tokens || e.batchSlots > 0 && len(job.inputs) > e.batchSlots-slots {
					next = job
					break collect
				}
				batch = append(batch, job)
				slots += len(job.inputs)
				tokens += job.tokens
			default:
				break collect
			}
		}
		e.runEmbeddingJobs(batch)
	}
}

func (e *embeddingEngine) runEmbeddingJobs(batch []embeddingJob) {
	if len(batch) == 1 {
		job := batch[0]
		hidden, err := e.forward(job.ctx, job.inputs)
		job.done <- embeddingReply{hidden, err}
		return
	}
	var inputs [][]int
	active := batch[:0]
	for _, job := range batch {
		if err := job.ctx.Err(); err != nil {
			job.done <- embeddingReply{err: err}
			continue
		}
		active = append(active, job)
		inputs = append(inputs, job.inputs...)
	}
	if len(active) == 0 {
		return
	}
	hidden, err := e.forward(context.Background(), inputs)
	if err == nil && len(hidden) != len(inputs) {
		err = fmt.Errorf("gollama: invalid embedding batch shape")
	}
	for _, job := range active {
		if err != nil {
			// A bad input in one group must not fail another client's request.
			rows, oneErr := e.forward(job.ctx, job.inputs)
			job.done <- embeddingReply{rows, oneErr}
			continue
		}
		n := len(job.inputs)
		job.done <- embeddingReply{hidden[:n:n], job.ctx.Err()}
		hidden = hidden[n:]
	}
}
