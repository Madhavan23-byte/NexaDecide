def get_value(input_data, key, default=0):
    """
    Safely gets value from input dictionary.
    """
    return input_data.get(key, default)


def build_recommendation_result(
    domain,
    risk_factors,
    positive_factors,
    action_plan,
    business_rules,
    final_summary
):
    """
    Standard output format for all recommendation results.
    """
    return {
        "domain": domain,
        "risk_factors": risk_factors,
        "positive_factors": positive_factors,
        "action_plan": action_plan,
        "business_rules": business_rules,
        "final_summary": final_summary
    }


# =========================================================
# MARKETING RECOMMENDATION ENGINE
# =========================================================
def marketing_recommendation(input_data, probability):
    risk_factors = []
    positive_factors = []
    action_plan = []
    business_rules = []

    budget = get_value(input_data, "budget")
    duration_days = get_value(input_data, "duration_days")
    discount_percent = get_value(input_data, "discount_percent")
    campaign_channel = get_value(input_data, "campaign_channel")
    customer_engagement = get_value(input_data, "customer_engagement")
    previous_purchases = get_value(input_data, "previous_purchases")
    target_age = get_value(input_data, "target_age")

    if customer_engagement < 40:
        risk_factors.append(
            "Customer engagement is low, so the campaign may not receive enough response from the target audience."
        )
        action_plan.append(
            "Improve engagement before campaign launch using personalized content, retargeting, or interactive campaign material."
        )
        business_rules.append(
            "Rule: If customer engagement is below 40, campaign response risk is considered high."
        )
    else:
        positive_factors.append(
            "Customer engagement is acceptable, which supports better campaign response."
        )

    if previous_purchases < 3:
        risk_factors.append(
            "Previous purchase count is low, which indicates weaker customer buying history."
        )
        action_plan.append(
            "Target customers with higher purchase history or create separate offers for new/low-purchase customers."
        )
    else:
        positive_factors.append(
            "Previous purchase history is strong enough to support campaign conversion."
        )

    if campaign_channel in ["SMS", "TV Ads"]:
        risk_factors.append(
            f"{campaign_channel} may be less flexible for targeted digital optimization compared to Email or Social Media."
        )
        action_plan.append(
            "Test Email or Social Media as an alternate channel for better tracking, segmentation, and optimization."
        )
    else:
        positive_factors.append(
            f"{campaign_channel} is suitable for targeted campaign optimization and performance tracking."
        )

    if budget < 50000:
        risk_factors.append(
            "Campaign budget is low, which may limit reach and optimization possibilities."
        )
        action_plan.append(
            "Increase budget or narrow the target audience to avoid underfunded campaign execution."
        )
    else:
        positive_factors.append(
            "Campaign budget is sufficient for controlled execution and performance improvement."
        )

    if discount_percent < 10:
        risk_factors.append(
            "Discount value is low, which may reduce customer motivation to respond."
        )
        action_plan.append(
            "Increase discount slightly or add value-based offers such as bundles, cashback, or limited-time deals."
        )
    elif discount_percent > 35:
        risk_factors.append(
            "Discount is very high, which may reduce profit margin even if response improves."
        )
        action_plan.append(
            "Check expected ROI before launching a high-discount campaign."
        )
    else:
        positive_factors.append(
            "Discount level is balanced and can support response without extreme margin pressure."
        )

    if duration_days < 10:
        risk_factors.append(
            "Campaign duration is short, so the campaign may not get enough time to reach the target audience."
        )
        action_plan.append(
            "Extend campaign duration or increase promotion intensity during the available period."
        )

    if target_age < 20 or target_age > 55:
        risk_factors.append(
            "Target age is near the edge of the supported audience range, so campaign behavior may be less predictable."
        )

    if probability >= 75:
        final_summary = (
            "The campaign has strong success potential. Continue with the current campaign plan, "
            "monitor engagement daily, and optimize channel performance during execution."
        )
    elif probability >= 50:
        final_summary = (
            "The campaign has moderate success potential. Improve weak factors before launch, especially engagement, "
            "channel choice, offer strength, and audience targeting."
        )
    else:
        final_summary = (
            "The campaign has high risk. Do not launch without optimization. Improve engagement, review channel strategy, "
            "adjust budget or offer, and compare alternate scenarios before execution."
        )

    return build_recommendation_result(
        domain="Marketing",
        risk_factors=risk_factors,
        positive_factors=positive_factors,
        action_plan=action_plan,
        business_rules=business_rules,
        final_summary=final_summary
    )


# =========================================================
# HR RECOMMENDATION ENGINE
# =========================================================
def hr_recommendation(input_data, probability):
    risk_factors = []
    positive_factors = []
    action_plan = []
    business_rules = []

    experience_years = get_value(input_data, "experience_years")
    salary_hike_percent = get_value(input_data, "salary_hike_percent")
    workload_score = get_value(input_data, "workload_score")
    training_hours = get_value(input_data, "training_hours")
    job_satisfaction = get_value(input_data, "job_satisfaction")
    performance_score = get_value(input_data, "performance_score")
    department = get_value(input_data, "department")

    if workload_score > 75:
        risk_factors.append(
            "Workload score is high, which may increase employee stress and attrition risk."
        )
        action_plan.append(
            "Reduce workload, redistribute tasks, or provide additional team support."
        )
        business_rules.append(
            "Rule: If workload is above 75, employee attrition risk is considered high."
        )
    else:
        positive_factors.append(
            "Workload is within a manageable range."
        )

    if job_satisfaction < 45:
        risk_factors.append(
            "Job satisfaction is low, which is a strong signal for possible attrition."
        )
        action_plan.append(
            "Conduct one-to-one discussion, identify dissatisfaction reasons, and prepare a retention plan."
        )
        business_rules.append(
            "Rule: If job satisfaction is below 45, HR intervention is recommended."
        )
    else:
        positive_factors.append(
            "Job satisfaction is acceptable and supports employee retention."
        )

    if salary_hike_percent < 8:
        risk_factors.append(
            "Salary hike percentage is low, which may reduce employee motivation."
        )
        action_plan.append(
            "Review compensation, promotion eligibility, or non-monetary benefits."
        )
    else:
        positive_factors.append(
            "Salary hike is reasonable and can support retention."
        )

    if training_hours < 20:
        risk_factors.append(
            "Training hours are low, which may reduce employee growth and engagement."
        )
        action_plan.append(
            "Provide upskilling programs, mentoring, or role-specific training."
        )
    else:
        positive_factors.append(
            "Training support is good and helps employee development."
        )

    if performance_score < 45:
        risk_factors.append(
            "Performance score is low, which may indicate role mismatch, skill gap, or disengagement."
        )
        action_plan.append(
            "Create a performance improvement plan with mentoring and clear goals."
        )
    else:
        positive_factors.append(
            "Performance score is healthy and supports retention confidence."
        )

    if experience_years < 1:
        risk_factors.append(
            "Employee is relatively new, so onboarding quality and early engagement are important."
        )
        action_plan.append(
            "Improve onboarding, buddy support, and early feedback sessions."
        )

    if department in ["Sales", "Operations"]:
        risk_factors.append(
            f"{department} department may have higher workload pressure depending on targets and operations demand."
        )
        action_plan.append(
            "Monitor department workload and manager support more closely."
        )

    if probability >= 75:
        final_summary = (
            "Employee retention probability is strong. Continue current HR support, maintain satisfaction, "
            "and monitor workload periodically."
        )
    elif probability >= 50:
        final_summary = (
            "Employee retention probability is moderate. HR should improve satisfaction, training, compensation, "
            "and workload balance."
        )
    else:
        final_summary = (
            "Employee attrition risk is high. Immediate HR action is required through manager discussion, "
            "workload balancing, compensation review, and career support."
        )

    return build_recommendation_result(
        domain="HR",
        risk_factors=risk_factors,
        positive_factors=positive_factors,
        action_plan=action_plan,
        business_rules=business_rules,
        final_summary=final_summary
    )


# =========================================================
# PROJECT MANAGEMENT RECOMMENDATION ENGINE
# =========================================================
def project_recommendation(input_data, probability):
    risk_factors = []
    positive_factors = []
    action_plan = []
    business_rules = []

    team_size = get_value(input_data, "team_size")
    budget = get_value(input_data, "budget")
    duration_days = get_value(input_data, "duration_days")
    complexity_score = get_value(input_data, "complexity_score")
    resource_availability = get_value(input_data, "resource_availability")
    previous_delay_count = get_value(input_data, "previous_delay_count")
    project_type = get_value(input_data, "project_type")

    if complexity_score > 75:
        risk_factors.append(
            "Project complexity is high, increasing the chance of delays, budget overrun, and execution risk."
        )
        action_plan.append(
            "Break the project into smaller milestones, reduce scope uncertainty, and increase monitoring frequency."
        )
        business_rules.append(
            "Rule: If complexity is above 75, project risk is considered high."
        )
    else:
        positive_factors.append(
            "Project complexity is within a manageable range."
        )

    if resource_availability < 50:
        risk_factors.append(
            "Resource availability is low, which can delay task completion and reduce project success probability."
        )
        action_plan.append(
            "Allocate additional resources, hire temporary support, or reduce non-critical tasks."
        )
        business_rules.append(
            "Rule: If resource availability is below 50, project execution risk increases."
        )
    else:
        positive_factors.append(
            "Resource availability is sufficient for project execution."
        )

    if previous_delay_count >= 3:
        risk_factors.append(
            "Previous delay count is high, indicating repeated schedule control issues."
        )
        action_plan.append(
            "Review delay root causes, add buffer time, and track critical tasks daily."
        )
    else:
        positive_factors.append(
            "Previous delay count is under control."
        )

    if team_size < 5:
        risk_factors.append(
            "Team size is small, which may create delivery pressure if project complexity is medium or high."
        )
        action_plan.append(
            "Increase team size or reduce project scope to match available capacity."
        )
    else:
        positive_factors.append(
            "Team size is adequate for project execution."
        )

    if budget < 150000:
        risk_factors.append(
            "Project budget is low, which may limit resources, tools, and contingency planning."
        )
        action_plan.append(
            "Recheck budget allocation and keep contingency reserve for risks."
        )
    else:
        positive_factors.append(
            "Project budget is reasonable for controlled execution."
        )

    if duration_days < 45 and complexity_score > 60:
        risk_factors.append(
            "Project duration is short compared to complexity, increasing delivery risk."
        )
        action_plan.append(
            "Extend timeline, reduce scope, or increase resources to match project complexity."
        )

    if project_type in ["Research", "Construction"]:
        risk_factors.append(
            f"{project_type} projects usually have higher uncertainty and require stronger risk monitoring."
        )
        action_plan.append(
            "Use milestone-based review and early risk identification for this project type."
        )

    if probability >= 75:
        final_summary = (
            "Project success probability is strong. Continue current planning, maintain regular monitoring, "
            "and keep risk buffer ready."
        )
    elif probability >= 50:
        final_summary = (
            "Project success probability is moderate. Improve resource allocation, reduce complexity, "
            "review budget, and monitor timeline closely."
        )
    else:
        final_summary = (
            "Project risk is high. Management should immediately review scope, resources, budget, timeline, "
            "and delay history before execution."
        )

    return build_recommendation_result(
        domain="Project Management",
        risk_factors=risk_factors,
        positive_factors=positive_factors,
        action_plan=action_plan,
        business_rules=business_rules,
        final_summary=final_summary
    )


# =========================================================
# MAIN RECOMMENDATION ROUTER
# =========================================================
def generate_advanced_recommendation(domain, input_data, probability):
    """
    Generates domain-specific explainable and actionable recommendations.
    """

    if domain == "Marketing":
        return marketing_recommendation(input_data, probability)

    if domain == "HR":
        return hr_recommendation(input_data, probability)

    if domain == "Project Management":
        return project_recommendation(input_data, probability)

    return build_recommendation_result(
        domain=domain,
        risk_factors=[],
        positive_factors=[],
        action_plan=[],
        business_rules=[],
        final_summary="No advanced recommendation available for this domain."
    )


def recommendation_to_text(recommendation_result):
    """
    Converts recommendation result into report-friendly text.
    """

    lines = []

    lines.append(recommendation_result["final_summary"])

    if recommendation_result["risk_factors"]:
        lines.append("\nRisk Factors:")
        for item in recommendation_result["risk_factors"]:
            lines.append(f"- {item}")

    if recommendation_result["positive_factors"]:
        lines.append("\nPositive Factors:")
        for item in recommendation_result["positive_factors"]:
            lines.append(f"- {item}")

    if recommendation_result["action_plan"]:
        lines.append("\nRecommended Action Plan:")
        for item in recommendation_result["action_plan"]:
            lines.append(f"- {item}")

    return "\n".join(lines)