package main

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/hyperledger/fabric-contract-api-go/contractapi"
)

const (
	membershipPending = "PENDING"
	membershipActive  = "ACTIVE"
	membershipQuorum  = 2
)

type MembershipRequest struct {
	DocType     string   `json:"docType"`
	MSPID       string   `json:"mspId"`
	HospitalID  string   `json:"hospitalId"`
	Name        string   `json:"name"`
	Status      string   `json:"status"`
	Approvals   []string `json:"approvals"`
	RequestedBy string   `json:"requestedBy"`
	ApprovedBy  string   `json:"approvedBy"`
	ActivatedBy string   `json:"activatedBy"`
	TxID        string   `json:"txId"`
	Timestamp   string   `json:"timestamp"`
}

func membershipKey(mspID string) string {
	return "MEMBERSHIP_" + mspID
}

// validateRegisteredHospitalRecord verifies the ledger identity of a hospital.
func validateRegisteredHospitalRecord(
	ctx contractapi.TransactionContextInterface,
	mspID string,
) error {
	data, err := ctx.GetStub().GetState("HOSPITAL_" + mspID)
	if err != nil {
		return err
	}
	if data == nil {
		return fmt.Errorf("hospital %s is not registered", mspID)
	}

	var hospital Hospital
	if err := json.Unmarshal(data, &hospital); err != nil {
		return fmt.Errorf("invalid hospital record for %s: %w", mspID, err)
	}
	if hospital.DocType != "hospital" || hospital.MSPID != mspID {
		return fmt.Errorf("hospital record identity mismatch for %s", mspID)
	}
	return nil
}

// RequestMembership creates an application-level membership request.
// The applicant MSP is always derived from the authenticated Fabric identity.
func (s *SmartContract) RequestMembership(
	ctx contractapi.TransactionContextInterface,
	hospitalID string,
	name string,
) error {
	msp, err := callerMSP(ctx)
	if err != nil {
		return err
	}

	admin, err := isOrganizationAdmin(ctx)
	if err != nil {
		return err
	}
	if !admin {
		return fmt.Errorf("organization administrator identity required")
	}

	if strings.TrimSpace(msp) == "" {
		return fmt.Errorf("caller MSP ID cannot be empty")
	}
	if hospitalID != msp {
		return fmt.Errorf("hospital ID must match the caller's MSP ID")
	}
	if strings.TrimSpace(name) == "" {
		return fmt.Errorf("hospital name cannot be empty")
	}

	// An already registered hospital cannot request membership again.
	hospital, err := ctx.GetStub().GetState("HOSPITAL_" + msp)
	if err != nil {
		return err
	}
	if hospital != nil {
		return fmt.Errorf("hospital %s is already registered", msp)
	}

	key := membershipKey(msp)
	existing, err := ctx.GetStub().GetState(key)
	if err != nil {
		return err
	}
	if existing != nil {
		return fmt.Errorf("membership request already exists for %s", msp)
	}

	txID, timestamp, err := transactionMetadata(ctx)
	if err != nil {
		return err
	}

	request := MembershipRequest{
		DocType:     "membershipRequest",
		MSPID:       msp,
		HospitalID:  hospitalID,
		Name:        strings.TrimSpace(name),
		Status:      membershipPending,
		Approvals:   []string{},
		RequestedBy: msp,
		TxID:        txID,
		Timestamp:   timestamp,
	}

	data, err := json.Marshal(request)
	if err != nil {
		return err
	}

	return ctx.GetStub().PutState(key, data)
}

// ApproveMembership records one approval per existing hospital MSP.
func (s *SmartContract) ApproveMembership(
	ctx contractapi.TransactionContextInterface,
	applicantMSP string,
) error {
	approverMSP, err := callerMSP(ctx)
	if err != nil {
		return err
	}

	admin, err := isOrganizationAdmin(ctx)
	if err != nil {
		return err
	}
	if !admin {
		return fmt.Errorf("organization administrator identity required")
	}

	if strings.TrimSpace(applicantMSP) == "" {
		return fmt.Errorf("applicant MSP ID cannot be empty")
	}
	if approverMSP == applicantMSP {
		return fmt.Errorf("applicant cannot approve its own membership")
	}

	// Only an already registered hospital may approve.
	if _, err := requireRegisteredHospital(ctx); err != nil {
		return fmt.Errorf("only registered hospitals may approve membership: %w", err)
	}
	if err := validateRegisteredHospitalRecord(ctx, approverMSP); err != nil {
		return fmt.Errorf("invalid approver hospital: %w", err)
	}

	key := membershipKey(applicantMSP)
	data, err := ctx.GetStub().GetState(key)
	if err != nil {
		return err
	}
	if data == nil {
		return fmt.Errorf("membership request not found")
	}

	var request MembershipRequest
	if err := json.Unmarshal(data, &request); err != nil {
		return err
	}

	if request.DocType != "membershipRequest" ||
		request.MSPID != applicantMSP ||
		request.HospitalID != applicantMSP {
		return fmt.Errorf("membership request identity mismatch")
	}

	if request.Status != membershipPending {
		return fmt.Errorf("membership request is not pending")
	}

	for _, existingMSP := range request.Approvals {
		if existingMSP == approverMSP {
			return fmt.Errorf("MSP %s has already approved this request", approverMSP)
		}
	}

	request.Approvals = append(request.Approvals, approverMSP)

	txID, timestamp, err := transactionMetadata(ctx)
	if err != nil {
		return err
	}
	request.TxID = txID
	request.Timestamp = timestamp

	updated, err := json.Marshal(request)
	if err != nil {
		return err
	}

	return ctx.GetStub().PutState(key, updated)
}

// ActivateMembership requires approvals from two distinct existing hospitals.
func (s *SmartContract) ActivateMembership(
	ctx contractapi.TransactionContextInterface,
	applicantMSP string,
) error {
	activatorMSP, err := callerMSP(ctx)
	if err != nil {
		return err
	}

	admin, err := isOrganizationAdmin(ctx)
	if err != nil {
		return err
	}
	if !admin {
		return fmt.Errorf("organization administrator identity required")
	}

	if strings.TrimSpace(applicantMSP) == "" {
		return fmt.Errorf("applicant MSP ID cannot be empty")
	}
	if _, err := requireRegisteredHospital(ctx); err != nil {
		return fmt.Errorf("only registered hospitals may activate membership: %w", err)
	}
	if err := validateRegisteredHospitalRecord(ctx, activatorMSP); err != nil {
		return fmt.Errorf("invalid activating hospital: %w", err)
	}

	key := membershipKey(applicantMSP)
	data, err := ctx.GetStub().GetState(key)
	if err != nil {
		return err
	}
	if data == nil {
		return fmt.Errorf("membership request not found")
	}

	var request MembershipRequest
	if err := json.Unmarshal(data, &request); err != nil {
		return err
	}

	if request.DocType != "membershipRequest" ||
		request.MSPID != applicantMSP ||
		request.HospitalID != applicantMSP {
		return fmt.Errorf("membership request identity mismatch")
	}

	if request.Status != membershipPending {
		return fmt.Errorf("membership request is not pending")
	}

	// Count unique approvals and revalidate that each approver
	// remains an existing registered hospital.
	uniqueApprovals := make(map[string]bool)

	for _, approver := range request.Approvals {
		if approver == applicantMSP {
			return fmt.Errorf("self-approval found in membership record")
		}

		if uniqueApprovals[approver] {
			continue
		}
		if err := validateRegisteredHospitalRecord(ctx, approver); err != nil {
			return fmt.Errorf("invalid approver %s: %w", approver, err)
		}

		uniqueApprovals[approver] = true
	}

	if len(uniqueApprovals) < membershipQuorum {
		return fmt.Errorf(
			"insufficient membership approvals: got %d, require %d",
			len(uniqueApprovals),
			membershipQuorum,
		)
	}

	if !uniqueApprovals[activatorMSP] {
		return fmt.Errorf("activating hospital must be one of the approving hospitals")
	}

	hospitalKey := "HOSPITAL_" + applicantMSP
	existing, err := ctx.GetStub().GetState(hospitalKey)
	if err != nil {
		return err
	}
	if existing != nil {
		return fmt.Errorf("hospital %s is already registered", applicantMSP)
	}

	txID, timestamp, err := transactionMetadata(ctx)
	if err != nil {
		return err
	}

	hospital := Hospital{
		DocType:      "hospital",
		HospitalID:   request.HospitalID,
		Name:         request.Name,
		MSPID:        applicantMSP,
		RegisteredBy: activatorMSP,
		TxID:         txID,
		Timestamp:    timestamp,
	}

	hospitalData, err := json.Marshal(hospital)
	if err != nil {
		return err
	}

	request.Status = membershipActive
	request.ApprovedBy = strings.Join(sortedMembershipApprovals(uniqueApprovals), ",")
	request.ActivatedBy = activatorMSP
	request.TxID = txID
	request.Timestamp = timestamp

	requestData, err := json.Marshal(request)
	if err != nil {
		return err
	}

	// Both writes occur in the same Fabric transaction.
	if err := ctx.GetStub().PutState(hospitalKey, hospitalData); err != nil {
		return err
	}

	return ctx.GetStub().PutState(key, requestData)
}

// GetMembershipRequest returns an application-level membership request.
func (s *SmartContract) GetMembershipRequest(
	ctx contractapi.TransactionContextInterface,
	applicantMSP string,
) (*MembershipRequest, error) {
	data, err := ctx.GetStub().GetState(membershipKey(applicantMSP))
	if err != nil {
		return nil, err
	}
	if data == nil {
		return nil, fmt.Errorf("membership request not found")
	}

	var request MembershipRequest
	if err := json.Unmarshal(data, &request); err != nil {
		return nil, err
	}

	return &request, nil
}

func sortedMembershipApprovals(approvals map[string]bool) []string {
	result := make([]string, 0, len(approvals))
	for msp := range approvals {
		result = append(result, msp)
	}

	// Deterministic ordering is important for Fabric endorsement.
	for i := 0; i < len(result); i++ {
		for j := i + 1; j < len(result); j++ {
			if result[j] < result[i] {
				result[i], result[j] = result[j], result[i]
			}
		}
	}

	return result
}
